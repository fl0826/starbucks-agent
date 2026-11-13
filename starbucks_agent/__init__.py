"""starbucks_agent —— 咖啡流程的 agent harness 骨架。

目的：真机服务（VLA / 导航 / PLC / LLM）尚未就绪时，先把编排流程跑通。

分层：
    contracts.py   端口契约（harness 唯一依赖的接口）
    adapters.py    mock / remote 两套实现 + 故障注入
    runtime.py     上下文、记忆、复核队列（全是代码，没有智能）
    skills.py      当前流程步骤，每步一个契约
    orchestrator.py 主循环：前置 → 执行 → 三态判定 → 路由
"""

__version__ = "0.1.0"

