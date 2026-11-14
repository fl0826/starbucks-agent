"""命令行入口：跑通流程、注入故障、看账本。

    python -m starbucks_agent --cups 1
    python -m starbucks_agent --cups 3 --inject pick_cup:vla:fail:1
    python -m starbucks_agent --cups 1 --inject seal_lid:vla:unknown:1
    python -m starbucks_agent --cups 2 --latency 300
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from .adapters import FaultPlan, build_ports
from .config import Config
from .orchestrator import Orchestrator
from .runtime import Memory, Runtime
from .scheduler import OrderScheduler


def _print_cup(summary: dict) -> None:
    print(f"\n=== cup {summary['cup']}  ({summary['order']}) ===")
    print(f"{'step':<16}{'station':<12}{'verdict':<9}{'try':>4}{'ms':>9}  degraded")
    for s in summary["steps"]:
        deg = ",".join(s["degraded"]) or "-"
        print(f"{s['step']:<16}{s['station']:<12}{s['verdict']:<9}"
              f"{s['attempts']:>4}{s['elapsed_s'] * 1000:>9.0f}  {deg}")
    tail = "OK" if summary["ok"] else f"ABORT ({summary['abort_reason']})"
    calls = " ".join(f"{k}={v}" for k, v in summary["calls"].items())
    print(f"-- {tail}  total={summary['elapsed_s']:.2f}s  {calls}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(prog="starbucks_agent")
    ap.add_argument("--cups", type=int, default=1, help="连续做几杯")
    ap.add_argument("--order", default="拿铁", help="订单文本，交给 LLM 解析配方")
    ap.add_argument("--inject", action="append", default=[],
                    metavar="STEP:PORT:OUTCOME[:N]",
                    help="注入故障，如 pick_cup:vla:fail:1")
    ap.add_argument("--impl", choices=("mock", "remote"), default=None,
                    help="mock | remote（默认读配置）")
    ap.add_argument("--config", default=None, help="YAML 配置文件路径")
    ap.add_argument("--latency", type=float, default=None, help="mock 模拟延迟 ms")
    ap.add_argument("--step-timeout", type=float, default=None, help="单个 VLA 步骤 watchdog 秒")
    ap.add_argument("--nav-timeout", type=float, default=None, help="单次导航 watchdog 秒")
    ap.add_argument("--memory", default="runs/memory.json", help="跨杯经验文件")
    ap.add_argument("--out", default="runs", help="账本输出目录")
    ap.add_argument("--json", action="store_true", help="以 JSON 输出")
    args = ap.parse_args(argv)

    cfg = Config.from_env(args.config)
    if args.impl:
        cfg = replace(
            cfg,
            impl=args.impl,
            request_impl_overrides={
                port: args.impl for port in ("nav", "vla", "llm")
            },
        )
    if args.latency is not None:
        cfg = replace(cfg, mock_latency_ms=args.latency)
    if args.step_timeout is not None:
        cfg = replace(cfg, step_timeout_s=args.step_timeout)
    if args.nav_timeout is not None:
        cfg = replace(cfg, nav_timeout_s=args.nav_timeout)

    faults = FaultPlan(args.inject)
    ports = build_ports(cfg, faults=faults)

    # llm.calls 需要跨杯累积，所以 Memory/Runtime 只建一次
    memory = Memory(args.memory)
    rt = Runtime(cfg=cfg, ports=ports, memory=memory)
    orch = Orchestrator(rt)
    scheduler = OrderScheduler(orch, cfg)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(1, args.cups + 1):
        scheduler.submit(args.order, cup_id=f"cup{i:03d}")
    all_summaries = scheduler.run_pending()
    for summary in all_summaries:
        (out_dir / f"{summary['cup']}.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if not args.json:
            _print_cup(summary)

    memory.save()

    if args.json:
        print(json.dumps(all_summaries, indent=2, ensure_ascii=False))
    else:
        ok = sum(1 for s in all_summaries if s["ok"])
        print(f"\n{ok}/{len(all_summaries)} cups ok"
              + (f"  (fault injections left: {faults.remaining()})" if faults.remaining() else ""))
    ok = sum(1 for s in all_summaries if s["ok"])
    return 0 if ok == len(all_summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())

