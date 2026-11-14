"""订单级 Harness 调度器。

它借鉴 RoboOS 的队列、订单状态、失败暂停和显式恢复，但保持当前项目的
单一 Runtime/单一机器人模型。以后接入多机器人时可以把 run_job 替换成
独立 Runtime worker，再开启并行执行。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass
class OrderJob:
    order: str
    cup_id: str
    attempts: int = 0
    status: str = "queued"
    summary: dict[str, Any] | None = None


class OrderScheduler:
    """订单队列 + 资源占用状态 + 失败暂停/恢复。"""

    def __init__(self, orchestrator, config) -> None:
        self.orchestrator = orchestrator
        self.config = config
        self.queue: deque[OrderJob] = deque()
        self.jobs: dict[str, OrderJob] = {}
        self.results: list[dict[str, Any]] = []
        self.paused = False
        self.active_cup: str | None = None

    def submit(self, order: str, cup_id: str) -> OrderJob:
        if cup_id in self.jobs:
            raise ValueError(f"duplicate cup_id: {cup_id}")
        job = OrderJob(order=order, cup_id=cup_id)
        self.jobs[cup_id] = job
        self.queue.append(job)
        return job

    def run_pending(self) -> list[dict[str, Any]]:
        """运行队列中的订单。共享单机资源时故意串行，避免状态交叉。"""
        while self.queue and not self.paused:
            job = self.queue.popleft()
            self.active_cup = job.cup_id
            job.status = "making"
            job.attempts += 1
            summary = self.orchestrator.run_cup(job.order, job.cup_id)
            job.summary = summary
            if summary.get("ok"):
                job.status = "completed"
                self.results.append(summary)
            elif job.attempts <= int(getattr(self.config, "order_retries", 0)):
                job.status = "queued"
                self.queue.appendleft(job)
            else:
                job.status = "failed"
                self.results.append(summary)
                if bool(getattr(self.config, "pause_on_order_failure", True)):
                    self.paused = True
            self.active_cup = None
        return list(self.results)

    def resume_failed(self, cup_id: str) -> None:
        job = self.jobs.get(cup_id)
        if job is None or job.status != "failed":
            raise ValueError(f"no failed order to resume: {cup_id}")
        job.status = "queued"
        self.paused = False
        self.queue.appendleft(job)

    def status(self, cup_id: str | None = None) -> dict[str, Any]:
        if cup_id is not None:
            job = self.jobs[cup_id]
            return {"cup": job.cup_id, "order": job.order, "status": job.status,
                    "attempts": job.attempts, "summary": job.summary}
        return {
            "paused": self.paused,
            "active_cup": self.active_cup,
            "queued": [job.cup_id for job in self.queue],
            "orders": {key: self.status(key) for key in self.jobs},
        }
