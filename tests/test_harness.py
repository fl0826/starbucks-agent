"""离线回归测试：配置、步骤编排和服务契约。"""

from __future__ import annotations

import json
import io
import base64
import logging
import shutil
import socket
import sys
import tempfile
from pathlib import Path
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import threading
import time
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from itertools import count, product
from copy import deepcopy
from dataclasses import replace
from unittest.mock import Mock, patch
from uuid import uuid4

from starbucks_agent.clients import LlmRemote, build_ports
from starbucks_agent.mock import FaultPlan
from starbucks_agent.config import Config, load_drinks
from starbucks_agent.engine import Orchestrator
from starbucks_agent.state import Memory, Observation, Runtime
from starbucks_agent.app import Handler, OrderScheduler, _exit_if_idle, check_teleop, run_orders


@contextmanager
def scratch_directory():
    if sys.platform != "win32":
        with tempfile.TemporaryDirectory() as folder:
            yield Path(folder)
        return
    # Windows 沙盒需要继承工作区的 ACL；tempfile 创建的私有目录可能不可写。
    folder = Path(__file__).resolve().parents[1] / "runs" / f"test-{uuid4().hex}"
    folder.mkdir(parents=True)
    try:
        yield folder
    finally:
        shutil.rmtree(folder)


TEST_WORKFLOW = (
    "accept_order", "prepare_cup", "add_syrup", "add_water", "brew",
    "add_milk", "add_ice", "seal_lid", "package", "deliver",
)
TEST_RECIPES = {
    "少糖拿铁": {"name": "少糖拿铁", "pumps": 1, "milk_ml": 30, "cubes": 4, "grams": 18.0},
    "拿铁": {"name": "拿铁", "pumps": 2, "milk_ml": 30, "cubes": 0, "grams": 18.0},
}


TEST_STATIONS = {
    f"station_{name}": {"name": name, "pose": [0.0, 0.0, 0.0]}
    for name in TEST_WORKFLOW if name != "accept_order"
}
for recipe in TEST_RECIPES.values():
    recipe["plan_steps"] = [
        {"id": name, "station": "" if name == "accept_order" else f"station_{name}"}
        for name in TEST_WORKFLOW
    ]


def make_runtime(injects: list[str] | None = None, **overrides) -> Runtime:
    """显式构造多点位测试流程，与现场单桌面配置分离。"""
    cfg = Config(
        impl="mock", mock_latency_ms=0.0, recovery_enabled=True,
        stations=deepcopy(TEST_STATIONS), recipes=deepcopy(TEST_RECIPES),
        instructions={**Config.from_env().instructions, "add_water": "将水加入饮用杯",
                      "package": "把咖啡放进袋子", "deliver": "把咖啡放到交付区"},
    )
    cfg = replace(cfg, **overrides)
    ports = build_ports(cfg, faults=FaultPlan(injects or []))
    return Runtime(cfg=cfg, ports=ports, memory=Memory(None))


def make_dynamic_runtime(injects: list[str] | None = None, *, step_timeout_s: float | None = None) -> Runtime:
    base = Config.from_env()
    drinks = deepcopy(base.drinks)
    # 视觉测试仅缩短动作等待，保持实际饮品步骤和完成判据。
    if step_timeout_s is not None:
        for drink in drinks.values():
            for step in drink["steps"]:
                step["timeout_s"] = step_timeout_s
    cfg = Config(
        impl="mock",
        mock_latency_ms=0.0,
        stations=base.stations,
        recipes=base.recipes,
        scene=base.scene,
        navigation_enabled=base.navigation_enabled,
        # 仅供旧的多点位/视觉夹具使用，现场默认菜单不再包含这两个步骤。
        instructions={**base.instructions, "package": "把咖啡放进袋子", "deliver": "把咖啡放到交付区"},
        drinks=drinks,
    )
    rt = Runtime(cfg=cfg, ports=build_ports(cfg, faults=FaultPlan(injects or [])), memory=Memory(None))
    if step_timeout_s is not None:
        stamps = count(1)

        def camera(step, timeout_s):
            stamp = next(stamps)
            return Observation(images={"head": f"frame-{stamp}"}, timestamp_ms=stamp)

        rt.ports.camera.inner.frame = camera
    return rt


def make_visual_runtime(*, wait_s: float = 0.001) -> Runtime:
    """使用两步真饮品计划和本地替身，测试远程视觉流程而不连接服务。"""
    from starbucks_agent.state import VlaResult

    rt = make_dynamic_runtime(step_timeout_s=wait_s)
    rt.cfg.drinks["latte"]["steps"] = rt.cfg.drinks["latte"]["steps"][:3]
    # 视觉循环夹具默认只测一次确认，敏感步骤的双确认由专门测试显式打开。
    for step in rt.cfg.drinks["latte"]["steps"]:
        step["completion_confirmations"] = 1
    rt.cfg = replace(rt.cfg, request_impl_overrides={"vla": "remote"})

    def running_infer(req):
        rt.ports.vla.inner.requests.append(req)
        return VlaResult(ok=True, request_id=req.request_id,
                         meta={"task_status": "running"})

    rt.ports.vla.inner.infer = running_infer
    return rt


def tabletop_actions(*, syrup: bool, ice: bool = False) -> list[str]:
    steps = ["prepare_cup", "brew"]
    if syrup:
        steps.append("add_syrup")
    steps.extend(["add_milk", "pour_coffee"])
    if ice:
        steps.append("add_ice")
    return steps + ["seal_lid"]


class TestStub(unittest.TestCase):
    def test_instruction_session_is_idempotent_and_history_is_not_success(self) -> None:
        from services.vla_stub.vla_stub import TaskStore
        store = TaskStore()
        first = {"request_id": "one", "step": "prepare_cup", "instruction": "取杯"}
        with patch("builtins.print"):
            self.assertTrue(store.accept(first)["ok"])
            self.assertTrue(store.accept(first)["ok"])
            busy = store.accept({"request_id": "two", "step": "brew", "instruction": "贴标"})
            self.assertEqual(busy["error"], "vla_busy")
            self.assertEqual(store.status()["received_count"], 1)
            store.cancel("other")
            self.assertEqual(store.status()["request_id"], "one")
            store.cancel("one")
        status = store.status()
        self.assertEqual(status["state"], "idle")
        self.assertEqual(status["history"][0]["instruction"], "取杯")
        self.assertEqual(status["history"][0]["end_reason"], "cancelled")
        self.assertNotIn("completed", status["history"][0])

    def test_vla_stub_root_returns_json_status_without_html(self) -> None:
        from services.vla_stub.vla_stub import Handler as StubHandler

        h = StubHandler.__new__(StubHandler)
        h.path = "/"
        h._json = Mock()
        h.do_GET()
        code, body = h._json.call_args.args
        self.assertEqual(code, 200)
        self.assertEqual(body["service"], "starbucks-vla-stub")
        self.assertIn("state", body)


class TestFlow(unittest.TestCase):
    def test_only_explicit_extra_sugar_dispatches_a_separate_syrup_step(self):
        variants = [("", 0), ("无糖", 0), ("不要加糖", 0), ("不用加糖", 0),
                    ("不要额外加糖", 0), ("也别给我再加糖", 0),
                    ("标准糖", 2), ("加糖", 2), ("三分糖", 1)]
        for drink, (sweetness, pumps) in product(("美式", "拿铁"), variants):
            with self.subTest(drink=drink, sweetness=sweetness):
                rt = make_dynamic_runtime()
                summary = Orchestrator(rt).run_cup(sweetness + drink, "syrup-order")
                self.assertTrue(summary["ok"], summary.get("abort_reason"))
                expected = tabletop_actions(syrup=bool(pumps))
                self.assertEqual([s["step"] for s in summary["steps"]], ["accept_order", *expected])
                requests = rt.ports.vla.inner.requests
                self.assertEqual([r.step for r in requests], expected)
                self.assertEqual([r.step for r in requests if "糖浆" in r.instruction],
                                 ["add_syrup"] if pumps else [])
                self.assertEqual(rt.ports.plant.syrup_pumps, pumps)
                self.assertEqual(rt.ports.plant.milk_ml, 240)
                self.assertEqual(rt.ports.plant.water_ml, 0)

    def test_anchors_stay_fixed_and_latest_slot_rolls(self):
        rt = make_visual_runtime(wait_s=20)
        rt.cfg = replace(rt.cfg, history_sample_interval_s=0.0)  # 关闭密采样，验证标准两锚点+动态全程槽
        steps = rt.cfg.drinks["latte"]["steps"]
        # 该测试只验证历史抽帧策略，关闭 brew 的双确认以保持原轮次断言。
        steps[-1]["completion_confirmations"] = 1
        steps[:] = [steps[-1], {"id": "deliver", "timeout_s": 20, "visual_history": True}]
        log, sent = [], []
        # 按 20 秒窗口推进：0s 下发前一张，10s、15s 两张等待帧，之后每轮验收取一张新帧（20s 起，每秒一张）。
        seconds = iter([0, 10, 15, 20, 21, 22, 23, 24, 25, 30, 40, 45, 50])

        def camera(step, timeout_s):
            second = next(seconds)
            log.append(("camera", step, second))
            return Observation(images={"head": f"{second}s"}, timestamp_ms=1 + second * 1000)

        infer = rt.ports.vla.inner.infer

        def dispatch(req):
            log.append(("infer", req.step, 0))
            return infer(req)

        def verify(p):
            sent.append(p)
            return {"completed": p["step"] == "deliver" or p["poll_index"] == 6}

        rt.ports.vla.inner.infer = dispatch
        rt.ports.camera.inner.frame = camera
        rt.ports.llm.inner.verify_completion = verify
        with patch.object(rt.stop_event, "wait", return_value=False):
            result = Orchestrator(rt).run_cup("拿铁", "history")
        self.assertTrue(result["ok"])
        self.assertEqual(log[:2], [("camera", "brew", 0), ("infer", "brew", 0)])
        self.assertEqual([p["observation"]["timestamp_ms"] for p in sent],
                         [1 + second * 1000 for second in (20, 21, 22, 23, 24, 25, 50)])
        self.assertEqual([s["completion_polls"] for s in result["steps"]], [6, 1])
        nows = (20, 21, 22, 23, 24, 25)
        for index, now in enumerate(nows):
            with self.subTest(poll=index + 1):
                history = sent[index]["history"]
                self.assertEqual(sent[index]["poll_index"], index + 1)
                self.assertLessEqual(len(history), 6)
                # 起点 PAST 0s 始终保留在首位，且后续轮次始终包含上一轮验收帧。
                self.assertEqual(history[0], ("PAST 0s", "0s"))
                if index > 0:
                    self.assertEqual(history[-1], (f"PAST {nows[index - 1]}s", f"{nows[index - 1]}s"))
                self.assertEqual(sent[index]["observation"]["images"]["head"], f"{now}s")
        # 下一步重新开始：历史缓存清空，标签重新从 0s 起算。
        self.assertEqual(sent[6]["poll_index"], 1)
        self.assertEqual(sent[6]["history"], [
            ("PAST 0s", "30s"), ("PAST 10s", "40s"), ("PAST 15s", "45s"),
        ])

    def test_example_image_takes_the_rolling_slot_not_an_anchor(self):
        from PIL import Image

        rt = make_visual_runtime(wait_s=20)
        rt.cfg = replace(rt.cfg, history_sample_interval_s=0.0)
        rt.cfg.drinks["latte"]["steps"] = rt.cfg.drinks["latte"]["steps"][1:2]
        sent = []
        seconds = iter([0, 10, 15, 20, 21, 22, 23, 24, 25, 26])

        def camera(step, timeout_s):
            second = next(seconds)
            return Observation(images={"head": f"{second}s"}, timestamp_ms=1 + second * 1000)

        def verify(p):
            sent.append(p)
            return {"completed": p["poll_index"] == 5}

        rt.ports.camera.inner.frame = camera
        rt.ports.llm.inner.verify_completion = verify
        with scratch_directory() as folder:
            example = folder / "example.png"
            Image.new("RGB", (8, 8), "blue").save(example)
            rt.cfg.drinks["latte"]["steps"][0]["success_example"] = str(example)
            with patch.object(rt.stop_event, "wait", return_value=False):
                result = Orchestrator(rt).run_cup("拿铁", "example-slot")
        self.assertTrue(result["ok"])
        for index, payload in enumerate(sent):
            with self.subTest(poll=index + 1):
                # 示例图占第 6 格，历史最多保留 5 格，且 PAST 0s 始终保留不被挤掉。
                self.assertLessEqual(len(payload["history"]), 5)
                self.assertEqual(payload["history"][0], ("PAST 0s", "0s"))
                self.assertTrue(payload["success_example"])

    def test_camera_recovers_after_reserved_time_before_first_montage(self):
        rt = make_visual_runtime(wait_s=0.01)
        rt.cfg.drinks["latte"]["steps"] = rt.cfg.drinks["latte"]["steps"][1:2]
        progress = {}
        stamps = iter((1, 1, 2))

        def camera(step, timeout_s):
            if progress.get("phase") != "waiting_frame":
                return Observation(source="unavailable")
            stamp = next(stamps)
            return Observation(images={"head": f"frame-{stamp}"}, timestamp_ms=stamp)

        verify = Mock(return_value={"completed": True})
        rt.ports.camera.inner.frame = camera
        rt.ports.llm.inner.verify_completion = verify
        result = Orchestrator(rt, on_progress=progress.update).run_cup("拿铁", "camera-recovers")
        self.assertTrue(result["ok"])
        verify.assert_called_once()
        payload = verify.call_args.args[0]
        self.assertEqual(payload["history"], [("PAST 0s", "frame-1")])
        self.assertEqual(payload["observation"]["images"]["head"], "frame-2")
        self.assertEqual(payload["poll_index"], 1)

    def test_one_montage_separates_example_from_current_and_requires_live_image(self):
        from PIL import Image, ImageColor
        def frame(color):
            buf = io.BytesIO()
            Image.new("RGB", (80, 60), color).save(buf, format="PNG")
            return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        llm = LlmRemote("http://unused", 1)
        llm.http.close()
        llm.http = Mock()
        llm.http.post.return_value = {"choices": [{"message": {"content": '{"completed":false}'}}]}
        with scratch_directory() as folder:
            path = folder / "sample.png"
            Image.new("RGB", (80, 60), "blue").save(path)
            prompt = {"instruction": "取杯贴标", "completion_check": "杯子已贴标并放稳"}
            history = [
                ("PAST 0s", frame("black")), ("PAST 8s", frame("red")),
                ("PAST 15s", frame("lime")), ("PAST 22s", frame("yellow")),
                ("PAST 30s", frame("cyan")), ("PAST 38s", frame("magenta")),
            ]
            payload = {**prompt, "history": history}
            self.assertFalse(llm.verify_completion(payload)["completed"])
            llm.http.post.assert_not_called()
            payload["observation"] = {"images": {"head": frame("white")}}
            cases = [
                (None, ["black", "red", "lime", "yellow", "cyan", "magenta"]),
                (str(path), ["black", "red", "lime", "yellow", "cyan", "blue"]),
            ]
            for example, colors in cases:
                with self.subTest(success_example=bool(example)):
                    llm.http.post.reset_mock()
                    self.assertFalse(llm.verify_completion({**payload, "success_example": example})["completed"])
                    llm.http.post.assert_called_once()
                    parts = llm.http.post.call_args.args[1]["messages"][1]["content"]
                    self.assertEqual(json.loads(parts[0]["text"]), prompt)
                    urls = [x["image_url"]["url"] for x in parts if x["type"] == "image_url"]
                    self.assertEqual(len(urls), 1)
                    with Image.open(io.BytesIO(base64.b64decode(urls[0].split(",")[1]))) as composite:
                        # NOW (34 + 60 = 94) + 2 rows x (28 + 225 = 253) = 600, width = 3 x 400 = 1200
                        self.assertEqual(composite.size, (1200, 600))
                        self.assertGreater(min(composite.getpixel((40, 64))), 245)  # NOW
                        for index, color in enumerate(colors):
                            row, col = divmod(index, 3)
                            pixel = composite.getpixel((40 + col * 400, 94 + row * 253 + 28 + 30))
                            for actual, channel in zip(pixel, ImageColor.getrgb(color)):
                                self.assertAlmostEqual(actual, channel, delta=12)

    def test_unknown_requires_diagnosis_for_all_step_types(self) -> None:
        for name in ("seal_lid", "add_milk", "prepare_cup"):
            with self.subTest(step=name):
                rt = make_runtime([f"{name}:vla:unknown:1"])
                summary = Orchestrator(rt).run_cup("拿铁", f"unknown-{name}")
                self.assertTrue(summary["ok"])
                step = next(row for row in summary["steps"] if row["step"] == name)
                self.assertEqual(step["attempts"], 2)
                self.assertEqual(step["verdict"], "pass")
                self.assertEqual(rt.ports.llm.inner.diagnoses[0]["verdict"], "unknown")
                if name == "seal_lid":
                    self.assertIn("unknown_on_irreversible", step["degraded"])

    def test_missing_plan_aborts_without_robot_calls(self) -> None:
        rt = make_runtime(recipes={"拿铁": {"name": "拿铁"}})
        summary = Orchestrator(rt).run_cup("拿铁", "missing-plan")
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["abort_reason"], "plan_missing")
        self.assertEqual(summary["steps"], [])
        self.assertEqual(rt.ports.vla.inner.requests, [])
        self.assertEqual(summary["calls"]["nav"], 0)

    def test_missing_or_invalid_instruction_aborts_before_any_step(self) -> None:
        for template, reason in ((None, "missing_instruction:brew"),
                                 ("萃取 {missing_field}", "invalid_instruction:brew")):
            with self.subTest(template=template):
                rt = make_dynamic_runtime()
                if template is None:
                    rt.cfg.instructions.pop("brew")
                else:
                    rt.cfg.instructions["brew"] = template
                summary = Orchestrator(rt).run_cup("拿铁", "bad-instruction")
                self.assertFalse(summary["ok"])
                self.assertIn(reason, summary["abort_reason"])
                self.assertEqual(summary["steps"], [])
                self.assertEqual(rt.ports.vla.inner.requests, [])
                self.assertEqual(summary["calls"]["nav"], 0)
                self.assertEqual(rt.ports.llm.inner.diagnoses, [])

    def test_single_table_never_calls_navigation(self) -> None:
        rt = make_dynamic_runtime()

        def forbidden(*args, **kwargs):
            self.fail("single-table orders must not query or command navigation")

        for method in ("status", "current_location", "go_to", "cancel"):
            setattr(rt.ports.nav.inner, method, forbidden)
        summary = Orchestrator(rt).run_cup("大杯冰拿铁", "single-table")
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["calls"]["nav"], 0)
        self.assertEqual(summary["steps"][0]["station"], "")
        self.assertEqual({step["station"] for step in summary["steps"][1:]}, {"coffee_table"})

    def test_future_station_override_can_enable_navigation(self) -> None:
        rt = make_dynamic_runtime()
        rt.cfg = replace(rt.cfg, navigation_enabled=True,
                         stations={**rt.cfg.stations, "ice_room": {"name": "冰块间", "pose": None}})
        ice = next(step for step in rt.cfg.drinks["latte"]["steps"] if step["id"] == "add_ice")
        ice["station"] = "ice_room"
        targets = []
        go_to = rt.ports.nav.inner.go_to

        def capture_goal(goal):
            targets.append((goal.step, goal.station))
            return go_to(goal)

        rt.ports.nav.inner.go_to = capture_goal
        summary = Orchestrator(rt).run_cup("冰拿铁", "expanded-scene")
        self.assertTrue(summary["ok"])
        self.assertEqual(targets, [("prepare_cup", "coffee_table"), ("add_ice", "ice_room"),
                                   ("seal_lid", "coffee_table")])

    def test_remote_measure_still_requires_visual_check_and_keeps_criteria_out_of_vla(self) -> None:
        from starbucks_agent.clients import VlaRemote

        rt = make_dynamic_runtime(step_timeout_s=0.01)
        # 使用替身 HTTP，确保本测试不触发真实远程请求。
        rt.cfg = replace(rt.cfg, request_impl_overrides={"vla": "remote"})
        sent = []

        class FakeVlaHttp:
            timeout_s = 1.0

            def get(self, path, **kwargs):
                return {"state": "idle"}

            def post(self, path, payload, **kwargs):
                if path == "/infer":
                    sent.append(dict(payload))
                return {"ok": True, "request_id": payload.get("request_id", ""),
                        "meta": {"task_status": "completed", "measure": {"cup_ready": True}}}

        remote = VlaRemote("http://unused", 1.0)
        remote.http = FakeVlaHttp()
        rt.ports.vla.inner = remote
        checked = []

        def verify(payload):
            checked.append(payload)
            return {"completed": len(checked) > 1}

        rt.ports.llm.inner.verify_completion = verify
        summary = Orchestrator(rt).run_cup("热拿铁", "remote-measure")
        self.assertTrue(summary["ok"])
        self.assertEqual(rt.memory.stats("prepare_cup"), {"pass": 1, "fail": 0, "unknown": 0})
        self.assertEqual(summary["steps"][1]["completion_polls"], 2)
        self.assertTrue(all(step["completion_polls"] >= 1 for step in summary["steps"][1:]))
        criteria = {step["id"]: step["completion_check"] for step in summary["plan"]
                    if "completion_check" in step}
        for payload in checked:
            self.assertEqual(payload["completion_check"], criteria[payload["step"]])
        for payload in sent:
            self.assertNotIn("completion_check", payload)

    def test_remote_retry_measure_still_waits_for_visual_success(self) -> None:
        from starbucks_agent.clients import VlaRemote

        rt = make_dynamic_runtime(step_timeout_s=0.01)
        rt.cfg = replace(rt.cfg, request_impl_overrides={"vla": "remote"}, recovery_enabled=True)
        events = []
        pick_attempts = 0

        class RetryVlaHttp:
            timeout_s = 1.0

            def get(self, path, **kwargs):
                return {"state": "idle"}

            def post(self, path, payload, **kwargs):
                nonlocal pick_attempts
                if path == "/infer":
                    events.append(("infer", payload["step"]))
                    if payload["step"] == "prepare_cup":
                        pick_attempts += 1
                        if pick_attempts == 1:
                            return {"ok": False, "error": "vla_failed",
                                    "meta": {"task_status": "failed"}}
                return {"ok": True, "request_id": payload.get("request_id", ""),
                        "meta": {"task_status": "completed", "measure": {"cup_ready": True}}}

        remote = VlaRemote("http://unused", 1.0)
        remote.http = RetryVlaHttp()
        rt.ports.vla.inner = remote
        pick_polls = 0

        def verify(payload):
            nonlocal pick_polls
            if payload["step"] == "prepare_cup":
                pick_polls += 1
            completed = payload["step"] != "prepare_cup" or pick_polls > 1
            events.append(("verify", payload["step"], completed))
            return {"completed": completed}

        rt.ports.llm.inner.verify_completion = verify
        summary = Orchestrator(rt).run_cup("热拿铁", "remote-retry-visual")
        self.assertTrue(summary["ok"])
        pick = next(step for step in summary["steps"] if step["step"] == "prepare_cup")
        self.assertEqual(pick["attempts"], 2)
        self.assertEqual(pick["completion_polls"], 2)
        self.assertIn("retry#1", pick["degraded"])
        self.assertEqual(events[:5], [
            ("infer", "prepare_cup"), ("infer", "prepare_cup"),
            ("verify", "prepare_cup", False), ("verify", "prepare_cup", True),
            ("infer", "brew"),
        ])

    def test_happy_path(self) -> None:
        rt = make_runtime()
        s = Orchestrator(rt).run_cup("少糖拿铁", "c1")
        self.assertTrue(s["ok"])
        self.assertEqual(len(s["steps"]), 10)
        self.assertTrue(all(x["verdict"] == "pass" for x in s["steps"]))
        # 所有物理操作都由 VLA 执行；只有 accept_order 不调用 VLA。
        self.assertEqual(s["calls"]["vla"], 9)

    def test_fail_then_retry(self) -> None:
        rt = make_runtime(["prepare_cup:vla:fail:1"])
        s = Orchestrator(rt).run_cup("拿铁", "c2")
        self.assertTrue(s["ok"])
        step = next(x for x in s["steps"] if x["step"] == "prepare_cup")
        self.assertEqual(step["attempts"], 2)
        self.assertIn("retry#1", step["degraded"])
        self.assertTrue(rt.ports.llm.inner.diagnoses)
        self.assertEqual(rt.ports.llm.inner.diagnoses[0]["verdict"], "fail")
        self.assertEqual(rt.ports.llm.inner.diagnoses[0]["observation"]["source"], "mock")

    def test_step_watchdog_turns_hanging_vla_into_timeout_diagnosis(self) -> None:
        """VLA 不返回时，本地 watchdog 取消请求并立即进入 GPT timeout case。"""
        rt = make_runtime(mock_latency_ms=30.0, timeout_s=0.005,
                          degrade_retries=0, recovery=Config.from_env().recovery)
        summary = Orchestrator(rt).run_cup("拿铁", "watchdog-1")
        self.assertFalse(summary["ok"])
        step = next(x for x in summary["steps"] if x["step"] == "prepare_cup")
        self.assertEqual(step["verdict"], "fail")
        self.assertIn("timeout", step["degraded"])
        self.assertEqual(step["diagnosis"]["case_id"], "timeout")
        self.assertTrue(rt.ports.llm.inner.diagnoses)
        self.assertEqual(rt.ports.llm.inner.diagnoses[0]["case_id"], "timeout")

    def test_navigation_watchdog_uses_same_timeout_case(self) -> None:
        """导航不返回时也取消请求并走统一 timeout 诊断。"""
        rt = make_runtime(mock_latency_ms=30.0, nav_timeout_s=0.005,
                          degrade_retries=0, recovery=Config.from_env().recovery)
        summary = Orchestrator(rt).run_cup("拿铁", "nav-watchdog-1")
        self.assertFalse(summary["ok"])
        step = next(x for x in summary["steps"] if x["step"] == "prepare_cup")
        self.assertEqual(step["diagnosis"]["case_id"], "timeout")
        self.assertIn("nav_failed", summary["abort_reason"] or "")

    def test_gpt_accept_is_blocked_without_recovery_permission(self) -> None:
        """GPT 不能绕过 recovery.yaml 直接放行失败步骤。"""
        rt = make_runtime(["prepare_cup:vla:fail:2"])
        rt.ports.llm.inner.diagnose = lambda payload: {"action": "accept"}
        summary = Orchestrator(rt).run_cup("拿铁", "accept-guard")
        self.assertFalse(summary["ok"])
        step = next(x for x in summary["steps"] if x["step"] == "prepare_cup")
        self.assertEqual(step["attempts"], 1)
        self.assertIn(step["diagnosis"]["action"], {"retry", "manual", "abort"})

    def test_dynamic_plan_controls_instruction_order(self) -> None:
        """LLM 只识别选项；执行顺序和 instruction 来自 YAML plan/config。"""
        rt = make_dynamic_runtime()
        summary = Orchestrator(rt).run_cup("大杯冰五分糖拿铁", "instruction-1")
        self.assertTrue(summary["ok"])
        self.assertEqual(
            [(req.step, req.instruction) for req in rt.ports.vla.inner.requests],
            [(step["id"], step["instruction"]) for step in summary["plan"] if step["id"] != "accept_order"],
        )

    def test_menu_instructions_omit_ingredient_quantities(self) -> None:
        from starbucks_agent.plan import render_instruction, resolve_recipe

        cfg = Config.from_env()
        for drink_id, drink in cfg.drinks.items():
            options = drink["options"]
            for size, serving, sweetness in product(options["size"], options["serving"], options["sweetness"]):
                with self.subTest(drink=drink_id, size=size, serving=serving, sweetness=sweetness):
                    selected = dict(drink_id=drink_id, size=size, serving=serving, sweetness=sweetness)
                    recipe = resolve_recipe("", selected, cfg.recipes, cfg.drinks)
                    steps = [s["id"] for s in recipe["plan_steps"]]
                    expected = tabletop_actions(syrup=sweetness != "none", ice=serving in ("less", "standard", "extra"))
                    self.assertEqual(steps, ["accept_order", *expected])
                    for step in recipe["plan_steps"]:
                        instruction = render_instruction(step["id"], cfg, recipe, step.get("instruction", ""))
                        self.assertNotRegex(instruction, r"\d|[零一二两三四五六七八九十百千]+\s*(?:克|毫升|泵|块)")
                        self.assertEqual("糖浆" in instruction, step["id"] == "add_syrup")
                        if step["id"] == "add_milk":
                            self.assertNotIn("糖", step["completion_check"])
                        if step["id"] == "add_syrup":
                            self.assertNotIn("牛奶", instruction)
                            self.assertIn("糖浆", step["completion_check"])

    def test_yaml_step_instruction_override_is_used(self) -> None:
        """训练后的单步 instruction 可以直接写到饮品 YAML，优先于占位模板。"""
        rt = make_dynamic_runtime()
        rt.cfg.drinks["latte"]["steps"][1]["instruction"] = "训练指令：从杯架取空杯"
        rt.cfg.drinks["latte"]["steps"][1]["timeout_s"] = 12.5
        rt.cfg.drinks["latte"]["steps"][1]["nav_timeout_s"] = 18.0
        summary = Orchestrator(rt).run_cup("拿铁", "instruction-override")
        self.assertEqual(rt.ports.vla.inner.requests[0].instruction, "训练指令：从杯架取空杯")
        pick = next(step for step in summary["steps"] if step["step"] == "prepare_cup")
        self.assertEqual(pick["instruction"], "训练指令：从杯架取空杯")
        self.assertEqual(pick["timeout_s"], 12.5)
        self.assertEqual(pick["nav_timeout_s"], 18.0)


    def test_unrecoverable_aborts(self) -> None:
        rt = make_runtime(["brew:vla:timeout:5"])
        s = Orchestrator(rt).run_cup("拿铁", "c5")
        self.assertFalse(s["ok"])
        self.assertIn("manual_intervention_required:brew", s["abort_reason"] or "")
        # 后面的步骤一个都不许跑
        self.assertNotIn("add_milk", [x["step"] for x in s["steps"]])

    def test_memory_accumulates(self) -> None:
        rt = make_runtime()
        orch = Orchestrator(rt)
        orch.run_cup("拿铁", "c6")
        orch.run_cup("拿铁", "c7")
        self.assertEqual(rt.memory.stats("prepare_cup")["pass"], 2)

    def test_vla_captures_fresh_observation_on_service_side(self) -> None:
        rt = make_runtime()
        summary = Orchestrator(rt).run_cup("拿铁", "obs-1")
        requests = rt.ports.vla.inner.requests
        self.assertGreaterEqual(len(requests), 2)
        # Agent 只替换 instruction；相机、关节和末端位姿由 VLA 服务获取。
        self.assertTrue(all("observation" not in vars(req) for req in requests))
        self.assertTrue(rt.ports.plant.cup_ready)
        self.assertIn("executing", [row["state"] for row in summary["transitions"]])

    def test_visual_poll_limit_allows_last_poll_and_resets_for_each_step(self) -> None:
        for limit, complete_on in ((2, 2), (None, 32)):
            with self.subTest(limit=limit):
                rt = make_visual_runtime()
                if limit is not None:
                    rt.cfg = replace(rt.cfg, max_visual_polls_per_step=limit)
                rt.ports.llm.inner.verify_completion = lambda payload: {
                    "completed": payload["poll_index"] == complete_on
                }
                summary = Orchestrator(rt).run_cup("拿铁", "poll-limit")
                self.assertTrue(summary["ok"], summary["abort_reason"])
                self.assertEqual([s["completion_polls"] for s in summary["steps"]], [0, complete_on, complete_on])
                self.assertEqual([req.step for req in rt.ports.vla.inner.requests], ["prepare_cup", "brew"])

    def test_visual_poll_limit_confirms_cancel_then_pauses_queue_without_retry(self) -> None:
        rt = make_visual_runtime()
        rt.cfg = replace(rt.cfg, max_visual_polls_per_step=2, recovery_enabled=True,
                         order_retries=3, pause_on_order_failure=False)
        polls = []
        cancel = rt.ports.vla.inner.cancel
        cancellations = []

        def incomplete(payload):
            polls.append(payload["poll_index"])
            if len(polls) > 2:
                rt.stop_event.set()  # 回归时让无限轮询结束并使断言失败。
            return {"completed": False}

        def delayed_cancel(request_id, cancel_token=""):
            cancellations.append(request_id)
            return len(cancellations) > 1 and cancel(request_id, cancel_token)

        rt.ports.llm.inner.verify_completion = incomplete
        rt.ports.vla.inner.cancel = delayed_cancel
        scheduler = OrderScheduler(Orchestrator(rt), rt.cfg)
        scheduler.submit("拿铁", "first")
        scheduler.submit("拿铁", "next")
        summaries = scheduler.run_pending()
        self.assertEqual(len(summaries), 1)
        summary = summaries[0]
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["abort_reason"], "visual_poll_limit_reached:prepare_cup")
        step = summary["steps"][-1]
        self.assertEqual((step["verdict"], step["error"], step["completion_polls"]),
                         ("unknown", "visual_poll_limit_reached", 2))
        self.assertEqual(polls, [1, 2])
        self.assertFalse(rt.stop_event.is_set())
        self.assertTrue(scheduler.paused)
        self.assertEqual(scheduler.status("first")["attempts"], 1)
        self.assertEqual(scheduler.status("next")["status"], "queued")
        self.assertEqual(rt.ports.llm.inner.diagnoses, [])
        requests = rt.ports.vla.inner.requests
        self.assertEqual([req.step for req in requests], ["prepare_cup"])
        self.assertEqual(cancellations, [requests[0].request_id] * 2)
        self.assertIn(requests[0].request_id, rt.ports.vla.inner._cancelled)

    def test_visual_poll_limit_counts_empty_frames_and_port_errors(self) -> None:
        for failure in ("camera_empty", "camera_frozen", "camera_error", "verifier_error"):
            with self.subTest(failure=failure):
                rt = make_visual_runtime()
                rt.cfg = replace(rt.cfg, max_visual_polls_per_step=2, timeout_s=0.05)
                if failure == "camera_empty":
                    rt.ports.camera.inner.frame = Mock(return_value=Observation(timestamp_ms=17))
                elif failure == "camera_frozen":
                    rt.ports.camera.inner.frame = Mock(return_value=Observation(images={"head": "same"}, timestamp_ms=17))
                elif failure == "camera_error":
                    rt.ports.camera.inner.frame = Mock(side_effect=TimeoutError("camera unavailable"))
                verify = Mock(side_effect=TimeoutError("verifier unavailable"))
                rt.ports.llm.inner.verify_completion = verify
                guard = threading.Timer(2.0, rt.stop_event.set)
                guard.start()
                try:
                    summary = Orchestrator(rt).run_cup("拿铁", "unavailable")
                finally:
                    guard.cancel()
                self.assertEqual(summary["abort_reason"], "visual_poll_limit_reached:prepare_cup")
                self.assertEqual(summary["steps"][-1]["completion_polls"], 2)
                self.assertEqual(verify.call_count, 2 if failure == "verifier_error" else 0)

    def test_negative_visual_poll_limit_is_rejected(self) -> None:
        self.assertEqual(Config().max_visual_polls_per_step, 0)
        with patch.dict("os.environ", {"COFFEE_MAX_VISUAL_POLLS_PER_STEP": "-1"}):
            with self.assertRaisesRegex(ValueError, "max_visual_polls_per_step"):
                Config.from_env()

    def test_visual_monitor_polls_until_completion(self) -> None:
        """VLA 没有完成信号时，预算后持续轮询多模态检查，不能一次 UNKNOWN 就停。"""
        from starbucks_agent.state import VlaResult

        rt = make_dynamic_runtime(step_timeout_s=0.01)
        rt.cfg = replace(
            rt.cfg,
            mock_latency_ms=0.0,
            step_timeout_s=0.001,
        )
        def running_infer(req):
            rt.ports.vla.inner.requests.append(req)
            return VlaResult(
                ok=True,
                request_id=req.request_id,
                meta={"task_status": "running", "subtask": req.step},
            )

        rt.ports.vla.inner.infer = running_infer
        polls = {"count": 0}

        def verify(payload):
            polls["count"] += 1
            if polls["count"] < 3:
                self.assertEqual(len(rt.ports.vla.inner.requests), 1)
                # 字符串 false 不能被当作 True 放行；false 后不能提前下发下一步。
                return {"completed": "false" if polls["count"] == 1 else False}
            return {"completed": polls["count"] >= 3}

        rt.ports.llm.inner.verify_completion = verify
        summary = Orchestrator(rt).run_cup("拿铁", "visual-monitor")
        self.assertTrue(summary["ok"])
        self.assertGreaterEqual(polls["count"], 3)
        self.assertGreater(summary["steps"][1]["completion_polls"], 1)

    def test_vision_log_records_each_verdict_once(self):
        from starbucks_agent.engine import configure_vision_log

        rt = make_visual_runtime()
        rt.cfg.drinks["latte"]["steps"] = rt.cfg.drinks["latte"]["steps"][:2]
        rt.cfg = replace(rt.cfg, llm_api_key="secret-for-test")
        rt.ports.llm.inner.verify_completion = Mock(side_effect=[
            {"completed": False}, {"completed": False, "reason": "camera_image_unavailable"},
            OSError("secret-for-test"), {"completed": True},
        ])
        logger = logging.getLogger("starbucks_agent.vision")
        old_level, old_propagate = logger.level, logger.propagate
        with scratch_directory() as folder, patch.object(logger, "handlers", []):
            path = folder / "vision.log"
            try:
                configure_vision_log(path)
                configure_vision_log(path)
                result = Orchestrator(rt, run_id="test-run").run_cup("拿铁", "cup001")
                lines = [
                    line for line in path.read_text(encoding="utf-8").splitlines()
                    if "轮次=" in line
                ]
            finally:
                for handler in logger.handlers:
                    handler.close()
                logger.setLevel(old_level)
                logger.propagate = old_propagate
        self.assertTrue(result["ok"])
        self.assertEqual(len(lines), 4)
        for i, (line, verdict) in enumerate(zip(lines, ["未完成", "相机无图", "识别异常", "完成"]), 1):
            for field in ("订单=test-run", "杯=cup001", "步骤=prepare_cup", "指令=", "验收=",
                          f"轮次={i}", f"结果={verdict}"):
                self.assertIn(field, line)
            self.assertNotIn("mock://front", line)
            self.assertNotIn("secret-for-test", line)

    def test_visual_polling_has_no_delay_between_results(self) -> None:
        rt = make_visual_runtime(wait_s=0.01)
        rt.cfg.drinks["latte"]["steps"] = rt.cfg.drinks["latte"]["steps"][:2]
        polls = []
        waits_at_checks = []
        def verify(payload):
            polls.append(payload["poll_index"])
            waits_at_checks.append(wait.call_count)
            return {"completed": len(polls) == 3}
        rt.ports.llm.inner.verify_completion = verify
        with patch.object(rt.stop_event, "wait", wraps=rt.stop_event.wait) as wait:
            summary = Orchestrator(rt).run_cup("拿铁", "continuous-poll")
        self.assertTrue(summary["ok"])
        self.assertEqual(polls, [1, 2, 3])
        self.assertGreater(waits_at_checks[0], 0)
        self.assertEqual(waits_at_checks, [wait.call_count] * 3)
        self.assertEqual(len(rt.ports.vla.inner.requests), 1)
        self.assertEqual(len(summary["steps"][1]["completion_latency_ms"]), 3)
        self.assertEqual(len(summary["steps"][1]["frame_latency_ms"]), 3)
        self.assertEqual(len(summary["steps"][1]["vision_cycle_latency_ms"]), 3)

    def test_progress_snapshot_exposes_vision_poll_details(self) -> None:
        rt = make_visual_runtime(wait_s=0.0)
        rt.cfg.drinks["latte"]["steps"] = rt.cfg.drinks["latte"]["steps"][:2]
        rt.cfg.drinks["latte"]["steps"][1]["completion_confirmations"] = 2
        replies = iter([
            {"completed": False, "reason": "杯子未就位"},
            {"completed": True, "reason": "首次确认到位"},
            {"completed": True, "reason": "连续二次确认到位"},
        ])
        rt.ports.llm.inner.verify_completion = lambda payload: next(replies)
        snapshots: list[dict] = []
        summary = Orchestrator(rt, on_progress=lambda snap: snapshots.append(dict(snap))).run_cup(
            "拿铁", "vision-progress"
        )
        self.assertTrue(summary["ok"])
        verifying = [s for s in snapshots if s.get("phase") == "verifying"]
        self.assertTrue(verifying)
        self.assertTrue(any(s.get("confirm_required") == 2 and s.get("confirm_streak") == 1 for s in verifying))
        self.assertTrue(any(s.get("confirm_streak") == 2 and "连续二次确认到位" in (s.get("vision_reason") or "") for s in verifying))
        self.assertTrue(any(isinstance(s.get("last_vision_ms"), (int, float)) for s in verifying))

    def test_manual_stop_during_visual_polling_cancels_and_does_not_advance(self) -> None:
        from starbucks_agent.state import VlaResult

        rt = make_dynamic_runtime(step_timeout_s=0.01)

        def running_infer(req):
            rt.ports.vla.inner.requests.append(req)
            return VlaResult(ok=True, request_id=req.request_id,
                             meta={"task_status": "running"})

        rt.ports.vla.inner.infer = running_infer
        def stop_after_observation(payload):
            rt.stop_event.set()
            return {"completed": False}

        rt.ports.llm.inner.verify_completion = stop_after_observation
        summary = Orchestrator(rt).run_cup("拿铁", "visual-stop")
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["abort_reason"], "manual_stop")
        self.assertEqual(len(rt.ports.vla.inner.requests), 1)
        self.assertIn(rt.ports.vla.inner.requests[0].request_id, rt.ports.vla.inner._cancelled)

    def test_elapsed_cup_time_does_not_prevent_next_step(self) -> None:
        rt = make_dynamic_runtime()
        clock = {"now": 0.0}
        parse = rt.ports.llm.inner.parse_recipe

        def slow_parse(text):
            clock["now"] = 301.0
            return parse(text)

        rt.ports.llm.inner.parse_recipe = slow_parse
        with patch("starbucks_agent.engine.time.perf_counter", side_effect=lambda: clock["now"]):
            summary = Orchestrator(rt).run_cup("拿铁", "budget-exceeded")
        self.assertTrue(summary["ok"])
        self.assertGreater(summary["elapsed_s"], 300)
        self.assertEqual(summary["steps"][-1]["step"], "seal_lid")

    def test_visual_false_keeps_same_request_even_after_300_seconds(self) -> None:
        rt = make_visual_runtime()
        clock = {"now": 0.0}
        events = []

        def verify(payload):
            clock["now"] += 301.0
            events.append(payload["step"])
            if len(events) <= 2:
                self.assertEqual([req.step for req in rt.ports.vla.inner.requests], ["prepare_cup"])
                return {"completed": False if len(events) == 1 else "true"}
            return {"completed": True}

        rt.ports.llm.inner.verify_completion = verify
        with patch("starbucks_agent.engine.time.perf_counter", side_effect=lambda: clock["now"]):
            summary = Orchestrator(rt).run_cup("拿铁", "long-visual-wait")
        self.assertTrue(summary["ok"])
        self.assertGreater(summary["elapsed_s"], 900)
        self.assertEqual(events, ["prepare_cup", "prepare_cup", "prepare_cup", "brew"])
        self.assertEqual([req.step for req in rt.ports.vla.inner.requests], ["prepare_cup", "brew"])
        self.assertEqual(rt.ports.llm.inner.diagnoses, [])

    def test_preallocated_wait_finishes_before_first_visual_call(self) -> None:
        rt = make_visual_runtime(wait_s=0.05)
        sent_at = {}
        infer = rt.ports.vla.inner.infer
        checks = []

        def record_infer(req):
            sent_at[req.step] = time.perf_counter()
            return infer(req)

        def verify(payload):
            checks.append(time.perf_counter() - sent_at[payload["step"]])
            return {"completed": True}

        rt.ports.vla.inner.infer = record_infer
        rt.ports.llm.inner.verify_completion = verify
        summary = Orchestrator(rt).run_cup("拿铁", "reserved-wait")
        self.assertTrue(summary["ok"])
        self.assertEqual(len(checks), 2)
        self.assertTrue(all(elapsed >= 0.045 for elapsed in checks), checks)

    def test_manual_stop_interrupts_normal_wait_without_visual_call(self) -> None:
        rt = make_visual_runtime(wait_s=30.0)
        accepted = threading.Event()
        infer = rt.ports.vla.inner.infer
        verify = Mock(return_value={"completed": True})

        def record_infer(req):
            result = infer(req)
            accepted.set()
            return result

        rt.ports.vla.inner.infer = record_infer
        rt.ports.llm.inner.verify_completion = verify
        summaries = []
        worker = threading.Thread(
            target=lambda: summaries.append(Orchestrator(rt).run_cup("拿铁", "stop-wait")),
            daemon=True,
        )
        worker.start()
        try:
            self.assertTrue(accepted.wait(1), "VLA instruction was not accepted")
            verify.assert_not_called()
        finally:
            rt.stop_event.set()
            worker.join(timeout=2)
        self.assertFalse(worker.is_alive(), "manual stop must interrupt the 30-second wait")
        self.assertEqual(summaries[0]["abort_reason"], "manual_stop")
        verify.assert_not_called()
        self.assertEqual(len(rt.ports.vla.inner.requests), 1)
        self.assertIn(rt.ports.vla.inner.requests[0].request_id, rt.ports.vla.inner._cancelled)

    def test_remote_empty_request_id_and_self_report_still_require_visual(self) -> None:
        from starbucks_agent.state import VlaResult

        rt = make_visual_runtime()

        def empty_id_infer(req):
            rt.ports.vla.inner.requests.append(req)
            return VlaResult(ok=True, request_id="", meta={
                "task_status": "completed", "measure": {"cup_ready": True},
            })

        verified = []
        rt.ports.vla.inner.infer = empty_id_infer
        rt.ports.llm.inner.verify_completion = lambda payload: (
            verified.append(payload["step"]) or {"completed": True}
        )
        summary = Orchestrator(rt).run_cup("拿铁", "empty-response-id")
        self.assertTrue(summary["ok"])
        self.assertEqual(verified, ["prepare_cup", "brew"])
        self.assertTrue(all(req.request_id in rt.ports.vla.inner._cancelled
                            for req in rt.ports.vla.inner.requests))

    def test_remote_custom_zero_ice_step_verifies_without_cancelling_an_empty_session(self) -> None:
        cfg = Config(
            impl="mock", navigation_enabled=False, mock_latency_ms=0.0, step_timeout_s=0.001,
            workflow=("accept_order", "add_ice"), instructions=Config.from_env().instructions,
            recipes={"去冰订单": {"name": "去冰订单", "cubes": 0}},
        )
        rt = Runtime(cfg=cfg, ports=build_ports(cfg), memory=Memory(None))
        rt.cfg = replace(cfg, request_impl_overrides={"vla": "remote"})
        verify = Mock(return_value={"completed": True})
        infer = Mock(side_effect=AssertionError("zero ice must not execute VLA"))
        cancel = Mock(side_effect=AssertionError("no VLA session exists to cancel"))
        rt.ports.llm.inner.verify_completion = verify
        rt.ports.vla.inner.infer = infer
        rt.ports.vla.inner.cancel = cancel
        timeout_guard = threading.Timer(1.0, rt.stop_event.set)
        timeout_guard.start()
        try:
            summary = Orchestrator(rt).run_cup("去冰订单", "zero-ice")
        finally:
            timeout_guard.cancel()
        self.assertTrue(summary["ok"], summary["abort_reason"])
        self.assertEqual(summary["steps"][-1]["step"], "add_ice")
        self.assertEqual(summary["steps"][-1]["verdict"], "pass")
        verify.assert_called_once()
        infer.assert_not_called()
        cancel.assert_not_called()

    def test_cancel_failure_blocks_next_instruction_and_only_retries_cancel(self) -> None:
        rt = make_visual_runtime()
        events = []
        infer = rt.ports.vla.inner.infer
        cancel = rt.ports.vla.inner.cancel
        first_id = {"value": ""}
        first_cancel_attempts = {"count": 0}

        def record_infer(req):
            first_id["value"] = first_id["value"] or req.request_id
            events.append(("infer", req.step))
            return infer(req)

        def flaky_cancel(request_id, cancel_token=""):
            events.append(("cancel", request_id == first_id["value"]))
            if request_id == first_id["value"]:
                first_cancel_attempts["count"] += 1
                self.assertEqual(len(rt.ports.vla.inner.requests), 1)
                if first_cancel_attempts["count"] == 1:
                    return False
            return cancel(request_id, cancel_token)

        rt.ports.vla.inner.infer = record_infer
        rt.ports.vla.inner.cancel = flaky_cancel
        summary = Orchestrator(rt).run_cup("拿铁", "cancel-confirmation")
        self.assertTrue(summary["ok"])
        self.assertEqual(events[:4], [
            ("infer", "prepare_cup"), ("cancel", True), ("cancel", True), ("infer", "brew"),
        ])
        self.assertEqual(rt.ports.llm.inner.diagnoses, [])

    def test_manual_stop_while_cancel_keeps_failing_does_not_reverify_or_advance(self) -> None:
        rt = make_visual_runtime()
        verify = Mock(return_value={"completed": True})
        cancellations = []

        def never_cancel(request_id, cancel_token=""):
            cancellations.append(request_id)
            if len(cancellations) >= 2:
                rt.stop_event.set()
            return False

        rt.ports.llm.inner.verify_completion = verify
        rt.ports.vla.inner.cancel = never_cancel
        summary = Orchestrator(rt).run_cup("拿铁", "stop-during-cancel")
        self.assertEqual(summary["abort_reason"], "manual_stop")
        verify.assert_called_once()
        self.assertGreaterEqual(len(cancellations), 2)
        self.assertEqual([req.step for req in rt.ports.vla.inner.requests], ["prepare_cup"])
        self.assertEqual(rt.ports.llm.inner.diagnoses, [])

    def test_manual_stop_wins_when_visual_api_returns_true_at_the_same_time(self) -> None:
        rt = make_visual_runtime()

        def stop_and_complete(payload):
            rt.stop_event.set()
            return {"completed": True}

        rt.ports.llm.inner.verify_completion = stop_and_complete
        summary = Orchestrator(rt).run_cup("拿铁", "stop-with-completion")
        self.assertEqual(summary["abort_reason"], "manual_stop")
        self.assertEqual([req.step for req in rt.ports.vla.inner.requests], ["prepare_cup"])
        self.assertIn(rt.ports.vla.inner.requests[0].request_id, rt.ports.vla.inner._cancelled)

    def test_recovery_is_disabled_by_default_and_does_not_resend(self) -> None:
        rt = make_dynamic_runtime(["prepare_cup:vla:fail:1"])
        rt.cfg = replace(rt.cfg, recovery=Config.from_env().recovery)
        self.assertFalse(rt.cfg.recovery_enabled)
        summary = Orchestrator(rt).run_cup("拿铁", "no-automatic-recovery")
        self.assertFalse(summary["ok"])
        self.assertEqual([req.step for req in rt.ports.vla.inner.requests], ["prepare_cup"])
        self.assertEqual(rt.ports.llm.inner.diagnoses, [])

    def test_disabled_recovery_also_blocks_configured_whole_cup_retries(self) -> None:
        rt = make_runtime(["prepare_cup:vla:fail:1"], recovery_enabled=False, order_retries=3)
        scheduler = OrderScheduler(Orchestrator(rt), rt.cfg)
        scheduler.submit("拿铁", "no-whole-cup-retry")
        summaries = scheduler.run_pending()
        self.assertEqual(len(summaries), 1)
        self.assertFalse(summaries[0]["ok"])
        self.assertEqual(scheduler.status("no-whole-cup-retry")["attempts"], 1)
        self.assertEqual([req.step for req in rt.ports.vla.inner.requests], ["prepare_cup"])

    def test_enabled_reobserve_checks_evidence_without_repeating_action(self) -> None:
        rt = make_runtime(["prepare_cup:vla:unknown:1"], step_timeout_s=0.001)
        rt.ports.llm.inner.diagnose = lambda payload: {
            "action": "reobserve", "case_id": payload["case_id"],
        }
        verify = Mock(return_value={"completed": True})
        rt.ports.llm.inner.verify_completion = verify
        summary = Orchestrator(rt).run_cup("拿铁", "reobserve-only")
        self.assertTrue(summary["ok"])
        self.assertEqual([req.step for req in rt.ports.vla.inner.requests].count("prepare_cup"), 1)
        verify.assert_called_once()

    def test_remote_recovery_catalog_cannot_accept_failed_execution(self) -> None:
        from starbucks_agent.state import VlaResult

        rt = make_visual_runtime()
        rt.cfg = replace(rt.cfg, recovery_enabled=True, recovery={
            "default_failure": {"actions": ["accept"], "default_action": "accept",
                                "allow_accept": True, "max_retries": 0},
        })

        def failed_infer(req):
            rt.ports.vla.inner.requests.append(req)
            return VlaResult(ok=False, request_id=req.request_id, error="execution_failed")

        rt.ports.vla.inner.infer = failed_infer
        rt.ports.llm.inner.diagnose = lambda payload: {"action": "accept"}
        summary = Orchestrator(rt).run_cup("拿铁", "remote-no-recovery-accept")
        self.assertFalse(summary["ok"])
        self.assertEqual([req.step for req in rt.ports.vla.inner.requests], ["prepare_cup"])
        self.assertEqual(summary["steps"][-1]["diagnosis"]["action"], "manual")

    def test_manual_stop_pauses_remaining_cups_even_when_failure_pause_is_off(self) -> None:
        rt = make_visual_runtime()
        rt.cfg = replace(rt.cfg, pause_on_order_failure=False, order_retries=3)

        def stop_during_verify(payload):
            rt.stop_event.set()
            return {"completed": False}

        rt.ports.llm.inner.verify_completion = stop_during_verify
        scheduler = OrderScheduler(Orchestrator(rt), rt.cfg)
        scheduler.submit("拿铁", "stop-cup-1")
        scheduler.submit("拿铁", "stop-cup-2")
        results = scheduler.run_pending()
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["abort_reason"], "manual_stop")
        self.assertTrue(scheduler.paused)
        self.assertEqual(scheduler.status("stop-cup-1")["attempts"], 1)
        self.assertEqual(scheduler.status("stop-cup-2")["status"], "queued")
        self.assertEqual(len(rt.ports.vla.inner.requests), 1)

    def test_navigation_failure_uses_unified_retry(self) -> None:
        rt = make_runtime(["prepare_cup:nav:fail:1"])
        summary = Orchestrator(rt).run_cup("拿铁", "nav-retry")
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["calls"]["nav"], 11)  # 10 go_to + 1 cancel

    def test_missing_location_cannot_skip_navigation(self) -> None:
        """导航状态缺少点位时，不能沿用旧位置直接跳过导航。"""
        from starbucks_agent.state import NavResult

        rt = make_runtime()
        rt.ports.nav.inner.current_location = lambda timeout_s=None: NavResult(ok=True)
        summary = Orchestrator(rt).run_cup("拿铁", "missing-location")
        self.assertTrue(summary["ok"])
        self.assertGreaterEqual(summary["calls"]["nav"], len(summary["steps"]) - 1)

    def test_order_scheduler_pauses_failed_queue(self) -> None:
        rt = make_runtime(["brew:vla:timeout:2"])
        scheduler = OrderScheduler(Orchestrator(rt), rt.cfg)
        scheduler.submit("拿铁", "queued-1")
        scheduler.submit("拿铁", "queued-2")
        results = scheduler.run_pending()
        self.assertEqual(len(results), 1)
        self.assertTrue(scheduler.paused)
        self.assertEqual(scheduler.status("queued-2")["status"], "queued")

    def test_mock_plant_resets_between_cups(self) -> None:
        rt = make_runtime()
        orch = Orchestrator(rt)
        orch.run_cup("拿铁", "reset-1")
        self.assertEqual(rt.ports.plant.syrup_pumps, 2)
        self.assertEqual([r.step for r in rt.ports.vla.inner.requests if "糖浆" in r.instruction], ["add_syrup"])
        orch.run_cup("拿铁", "reset-2")
        self.assertEqual(rt.ports.plant.syrup_pumps, 2)

    def test_unknown_order_aborts(self) -> None:
        summary = Orchestrator(make_runtime()).run_cup("未知饮品", "unknown-order")
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["abort_reason"], "recipe_not_found")

    def test_failed_call_cannot_pass_from_stale_measure(self) -> None:
        from starbucks_agent.state import Verdict
        from starbucks_agent.state import Ctx, StepOutcome
        from starbucks_agent.plan import _at_least

        oracle = _at_least("syrup_pumps", 2)
        outcome = StepOutcome(ok=False, meta={"measure": {"syrup_pumps": 2}})
        self.assertEqual(oracle(outcome, Ctx(cup_id="stale-measure")), Verdict.FAIL)

    def test_malformed_measure_becomes_unknown(self) -> None:
        from starbucks_agent.state import Verdict
        from starbucks_agent.state import Ctx, StepOutcome
        from starbucks_agent.plan import _at_least

        oracle = _at_least("water_ml", 240)
        outcome = StepOutcome(ok=True, meta={"measure": {"water_ml": "not-a-number"}})
        self.assertEqual(oracle(outcome, Ctx(cup_id="bad-measure")), Verdict.UNKNOWN)


class TestPortContract(unittest.TestCase):
    """检查 mock 和替身 HTTP 响应的接口契约。"""

    def _ports(self):
        return build_ports(Config(impl="mock", mock_latency_ms=0.0))


    def test_nav_returns_station(self) -> None:
        from starbucks_agent.state import NavGoal

        r = self._ports().nav.go_to(NavGoal(step="prepare_cup", station="cup_stack"))
        self.assertTrue(r.ok)
        self.assertEqual(r.station, "cup_stack")

    def test_status_and_location_contract(self) -> None:
        ports = self._ports()
        self.assertEqual(ports.nav.status().state, "idle")
        self.assertEqual(ports.nav.current_location().station, "counter")
        self.assertEqual(ports.vla.status().state, "idle")

    def test_vla_controls_operation_and_returns_measure(self) -> None:
        from starbucks_agent.state import VlaRequest

        r = self._ports().vla.infer(
            VlaRequest(step="add_syrup", instruction="加入 1 泵糖浆")
        )
        self.assertTrue(r.ok)
        self.assertEqual(r.meta["measure"]["syrup_pumps"], 1)

    def test_vla_has_no_execution_deadline_and_navigation_keeps_its_deadline(self) -> None:
        from starbucks_agent.clients import CameraRemote, NavRemote, VlaRemote
        from starbucks_agent.state import NavGoal, VlaRequest

        class CaptureHttp:
            timeout_s = 5.0

            def __init__(self, response):
                self.response = response
                self.payloads = []
                self.timeouts = []

            def post(self, path, payload, **kwargs):
                self.payloads.append((path, payload))
                self.timeouts.append(kwargs.get("timeout_s"))
                return self.response

            def get(self, path, **kwargs):
                self.payloads.append((path, kwargs))
                return {"ok": True, "observation": {"images": {"head": "data:image/jpeg;base64,x"}}}

        vla_http = CaptureHttp({"ok": True, "meta": {"measure": {}}})
        vla = VlaRemote("http://unused", 5.0)
        vla.http = vla_http
        vla.infer(VlaRequest(step="prepare_cup"))
        self.assertNotIn("deadline_ms", vla_http.payloads[0][1])
        self.assertEqual(vla_http.timeouts[0], 5.0)
        self.assertNotIn("observation", vla_http.payloads[0][1])
        self.assertEqual(set(vla_http.payloads[0][1]), {"step", "instruction", "request_id", "cancel_token"})

        nav_http = CaptureHttp({"ok": True, "station": "cup_stack", "meta": {"measure": {}}})
        nav = NavRemote("http://unused", 5.0)
        nav.http = nav_http
        nav.go_to(NavGoal(step="prepare_cup", station="cup_stack"))
        self.assertIsInstance(nav_http.payloads[0][1]["deadline_ms"], int)

        camera_http = CaptureHttp(None)
        camera = CameraRemote("http://unused", 5.0, ("head",))
        camera.http = camera_http
        frame = camera.frame("prepare_cup")
        self.assertIn("camera=head", camera_http.payloads[0][0])
        self.assertIn("head", frame.images)

    def test_order_parser_calls_only_chat_completions(self):
        llm = LlmRemote("http://unused", 1.0, drinks={"mocha": {"name": "摩卡", "aliases": ["摩卡咖啡"]}})
        try:
            with patch.object(llm.http, "post", return_value={
                "choices": [{"message": {"content": '{"drink_id":"mocha","size":"large"}'}}]
            }) as post:
                self.assertEqual(llm.parse_recipe("大杯摩卡"), {"drink_id": "mocha", "size": "large"})
                self.assertEqual([c.args[0] for c in post.call_args_list], ["/chat/completions"])
                menu_prompt = post.call_args.args[1]["messages"][0]["content"]
                for term in ("mocha", "摩卡咖啡"):
                    self.assertIn(term, menu_prompt)
        finally:
            llm.close()

    def test_remote_llm_parse_falls_back_to_yaml_recipe(self) -> None:
        from urllib.error import URLError

        class FailingHttp:
            def post(self, path, payload):
                raise URLError("service unavailable")

        llm = LlmRemote(
            "http://unused", 1.0,
            recipes={"少糖拿铁": {"name": "少糖拿铁", "pumps": 1}},
        )
        llm.http = FailingHttp()
        recipe = llm.parse_recipe("少糖拿铁")
        self.assertEqual(recipe["pumps"], 1)

    def test_remote_visual_verifier_without_images_never_calls_http(self) -> None:
        llm = LlmRemote("http://unused", 1.0)
        llm.http = Mock()
        for observation in ({}, {"images": {}}, {"images": {"head": ""}},
                            {"images": {"head": {"url": ""}}}):
            with self.subTest(observation=observation):
                result = llm.verify_completion({"step": "prepare_cup", "instruction": "取杯",
                                                "observation": observation})
                self.assertEqual(result, {"completed": False, "reason": "camera_image_unavailable"})
        llm.http.post.assert_not_called()

    def test_visual_api_uses_one_short_request_and_provider_specific_options(self) -> None:
        for url in ("https://api.deepseek.com", "https://relay.example/v1"):
            with self.subTest(url=url):
                llm = LlmRemote(url, 1.0, model="vision-model")
                llm.http.close()
                llm.http = Mock()
                llm.http.post.return_value = {"choices": [{"message": {"content": '{"completed":false}'}}]}
                result = llm.verify_completion({
                    "instruction": "取杯", "completion_check": "杯子已离开杯架",
                    "observation": {"images": {"head": "data:image/jpeg;base64,AA=="}},
                })
                self.assertEqual(result, {"completed": False})
                llm.http.post.assert_called_once()
                path, payload = llm.http.post.call_args.args
                self.assertEqual(path, "/chat/completions")
                self.assertEqual(payload["max_tokens"], 96)
                self.assertEqual(len(payload["messages"][1]["content"]), 2)
                if "api.deepseek.com" in url:
                    self.assertEqual(payload["thinking"], {"type": "disabled"})
                else:
                    self.assertNotIn("thinking", payload)
                llm.close()

    def test_visual_api_normalizes_provider_completion_aliases(self) -> None:
        llm = LlmRemote("http://unused", 1.0)
        llm.http.close()
        llm.http = Mock()
        payload = {
            "instruction": "压盖并落位",
            "completion_check": "杯盖压紧且成品杯已落位",
            "observation": {"images": {"head": "data:image/jpeg;base64,AA=="}},
        }
        cases = [
            ('{"done":true}', {"completed": True}),
            ('{"success":false}', {"completed": False}),
            ('{"完成":true}', {"completed": True}),
            ('{"ok":true}', {"completed": False, "reason": "invalid_completion_schema"}),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                llm.http.post.return_value = {"choices": [{"message": {"content": raw}}]}
                self.assertEqual(llm.verify_completion(payload), expected)
        llm.close()

    def test_per_port_impl_override(self) -> None:
        cfg = Config(impl="remote", impl_overrides={"llm": "mock"})
        self.assertEqual(cfg.impl_for("llm"), "mock")
        self.assertEqual(cfg.impl_for("nav"), "remote")
        with self.assertRaises(ValueError):
            Config(impl="moc")

    def test_explicit_request_impl_beats_environment(self) -> None:
        cfg = Config(impl="mock", request_impl_overrides={"nav": "mock"})
        with patch.dict("os.environ", {"COFFEE_NAV_IMPL": "remote"}):
            self.assertEqual(cfg.impl_for("nav"), "mock")

    def test_unverified_never_advances_when_vision_or_action_port_is_remote(self) -> None:
        for port in ("vla", "camera", "llm"):
            with self.subTest(port=port):
                rt = make_visual_runtime()
                rt.cfg = replace(rt.cfg, request_impl_overrides={port: "remote"})
                polls = []

                def verify(payload):
                    polls.append(payload["step"])
                    if len(polls) == 2:
                        rt.stop_event.set()
                    return {"completed": False}

                rt.ports.llm.inner.verify_completion = verify
                summary = Orchestrator(rt).run_cup("拿铁", f"simulation-guard-{port}")
                self.assertEqual(summary["abort_reason"], "manual_stop")
                self.assertEqual(polls, ["prepare_cup", "prepare_cup"])
                self.assertEqual([req.step for req in rt.ports.vla.inner.requests], ["prepare_cup"])

    def test_remote_vla_requires_vision_even_with_recovery_enabled(self) -> None:
        rt = make_visual_runtime()
        rt.cfg = replace(rt.cfg, recovery_enabled=True)
        verify = Mock(return_value={"completed": True})
        rt.ports.llm.inner.verify_completion = verify
        summary = Orchestrator(rt).run_cup("拿铁", "remote-mode-guard")
        self.assertTrue(summary["ok"])
        self.assertEqual(verify.call_count, 2)

    def test_yaml_impl_overrides_are_loaded(self) -> None:
        with patch(
            "starbucks_agent.config.load_settings",
            return_value={"runtime": {"impl": "remote", "impl_overrides": {"llm": "mock"}}},
        ):
            cfg = Config.from_env()
        self.assertEqual(cfg.impl, "remote")
        self.assertEqual(cfg.impl_for("llm"), "mock")

    def test_remote_non_json_is_transport_failure(self) -> None:
        from starbucks_agent.clients import VlaRemote
        from starbucks_agent.state import VlaRequest

        class BadJsonHttp:
            timeout_s = 1.0

            def post(self, path, payload, **kwargs):
                raise ValueError("invalid json")

        vla = VlaRemote("http://unused", 1.0)
        vla.http = BadJsonHttp()
        result = vla.infer(VlaRequest(step="prepare_cup"))
        self.assertFalse(result.ok)
        self.assertIn("transport:ValueError", result.error or "")

    def test_external_config_loads_scene_drinks_and_llm(self) -> None:
        cfg = Config.from_env()
        self.assertFalse(cfg.recovery_enabled)
        self.assertEqual(cfg.recipes, {})
        self.assertIsNone(cfg.scene["stations"]["coffee_table"]["pose"])
        self.assertFalse(cfg.navigation_enabled)
        self.assertEqual(cfg.impl_for("nav"), "mock")
        for port in ("vla", "camera", "llm"):
            self.assertEqual(cfg.impl_for(port), "remote")
        self.assertTrue(cfg.llm_model.strip())
        self.assertEqual(set(cfg.drinks), {"americano", "latte"})
        self.assertEqual(cfg.recovery, {})
        with patch.dict("os.environ", {"COFFEE_RECOVERY_ENABLED": "true"}):
            self.assertIn("grasp_failed", Config.from_env().recovery)

    def test_drink_visual_history_default_and_explicit_opt_out(self) -> None:
        with scratch_directory() as directory:
            (directory / "custom.yaml").write_text(
                "steps:\n  - id: accept_order\n  - id: prepare_cup\n  - id: deliver\n    visual_history: false\n",
                encoding="utf-8",
            )
            accept, prepare, deliver = load_drinks(directory)["custom"]["steps"]
        self.assertNotIn("visual_history", accept)
        self.assertIs(prepare["visual_history"], True)
        self.assertIs(deliver["visual_history"], False)

    def test_drink_step_budgets_override_global_fallback(self) -> None:
        rt = make_dynamic_runtime()
        for drink in rt.cfg.drinks.values():
            for step in drink["steps"]:
                with self.subTest(drink=drink["id"], step=step["id"], when=step.get("when")):
                    if step["id"] == "accept_order":
                        self.assertFalse(step.get("visual_history"))
                        continue
                    expected_timeout = {
                        "prepare_cup": 30.0,
                        "brew": 10.0,
                        "add_syrup": 20.0,
                        "add_milk": 55.0,
                        "pour_coffee": 35.0,
                        "add_ice": 20.0,
                        "seal_lid": 40.0,
                    }[step["id"]]
                    self.assertEqual(step["timeout_s"], expected_timeout)
                    expected_confirmations = 2 if step["id"] in {"brew", "add_milk", "pour_coffee"} else 1
                    self.assertEqual(step.get("completion_confirmations", 1), expected_confirmations)
                    self.assertIs(step["visual_history"], True)
                    self.assertTrue(step["completion_check"].strip())
                    self.assertTrue(isinstance(step.get("completion_criteria"), dict) and step["completion_criteria"])
                    if step["id"] == "brew":
                        self.assertIn("银色按键面板", step["completion_check"])
                        self.assertIn("向左撤离", step["completion_check"])
                        self.assertEqual(
                            set(step["completion_criteria"]),
                            {"pitcher_moved_to_machine", "button_pressed", "hand_withdrawn"},
                        )
        rt.cfg = replace(rt.cfg, step_timeout_s=99.0, nav_timeout_s=88.0)
        summary = Orchestrator(rt).run_cup("大杯热拿铁", "drink-budgets")
        self.assertTrue(summary["ok"])
        pick = next(step for step in summary["steps"] if step["step"] == "prepare_cup")
        self.assertEqual(pick["timeout_s"], 30.0)
        self.assertEqual(pick["nav_timeout_s"], 88.0)

    def test_sensitive_steps_require_two_new_visual_confirmations(self) -> None:
        rt = make_visual_runtime()
        rt.cfg.drinks["latte"]["steps"][2]["completion_confirmations"] = 2
        polls = {}

        def verify(payload):
            step = payload["step"]
            polls[step] = polls.get(step, 0) + 1
            required = 2 if step in {"brew", "add_milk"} else 1
            return {"completed": polls[step] >= required}

        rt.ports.llm.inner.verify_completion = verify
        summary = Orchestrator(rt).run_cup("热拿铁", "confirmation-guard")
        self.assertTrue(summary["ok"])
        brew = next(item for item in summary["steps"] if item["step"] == "brew")
        self.assertGreaterEqual(brew["completion_polls"], 2)

        rt = make_visual_runtime()
        rt.cfg.drinks["latte"]["steps"] = deepcopy(rt.cfg.drinks["americano"]["steps"])
        polls = {}
        rt.ports.llm.inner.verify_completion = verify
        summary = Orchestrator(rt).run_cup("热拿铁", "confirmation-milk")
        self.assertTrue(summary["ok"])
        milk = next(item for item in summary["steps"] if item["step"] == "add_milk")
        self.assertGreaterEqual(milk["completion_polls"], 2)

    def test_llm_selection_is_completed_by_yaml_defaults(self) -> None:
        from starbucks_agent.plan import resolve_recipe

        cfg = Config.from_env()
        recipe = resolve_recipe(
            "大杯拿铁",
            {"drink_id": "latte", "size": "large"},
            cfg.recipes,
            cfg.drinks,
        )
        self.assertEqual(recipe["size"], "large")
        self.assertEqual(recipe["sweetness"], "none")
        self.assertEqual(recipe["pumps"], 0)
        self.assertNotIn("add_syrup", [s["id"] for s in recipe["plan_steps"]])
        self.assertEqual(recipe["milk_ml"], 300)
        self.assertTrue(recipe["plan_steps"])

    def test_extra_syrup_requires_a_supported_customer_selection(self) -> None:
        from starbucks_agent.plan import resolve_recipe

        cfg = Config.from_env()
        cases = [
            ("大杯拿铁", "standard", "none"),
            ("拿铁不额外加糖", "standard", "none"),
            ("拿铁，加糖", None, "standard"),
            ("拿铁，七分糖", "standard", "7"),
            ("", "standard", "standard"),
            ("", "unknown_option", "none"),
        ]
        for order, llm_sweetness, expected in cases:
            with self.subTest(order=order, llm_sweetness=llm_sweetness):
                parsed = {"drink_id": "latte"}
                if llm_sweetness is not None:
                    parsed["sweetness"] = llm_sweetness
                recipe = resolve_recipe(order, parsed, cfg.recipes, cfg.drinks)
                self.assertEqual(recipe["sweetness"], expected)
                self.assertEqual([s["id"] for s in recipe["plan_steps"]],
                                 ["accept_order", *tabletop_actions(syrup=expected != "none")])

    def test_step_and_nav_timeout_maps_are_configurable(self) -> None:
        """default.yaml 的逐步骤预算会分别约束 VLA 和导航。"""
        rt = make_runtime(step_timeouts={"prepare_cup": 12.5}, nav_timeouts={"prepare_cup": 18.0})
        summary = Orchestrator(rt).run_cup("拿铁", "timeout-map")
        pick = next(step for step in summary["steps"] if step["step"] == "prepare_cup")
        self.assertEqual(pick["timeout_s"], 12.5)
        self.assertEqual(pick["nav_timeout_s"], 18.0)

    def test_dynamic_iced_large_sweet_latte_plan(self) -> None:
        rt = make_dynamic_runtime()
        summary = Orchestrator(rt).run_cup("大杯冰五分糖拿铁", "dynamic-latte")
        self.assertTrue(summary["ok"])
        names = [step["step"] for step in summary["steps"]]
        self.assertIn("add_ice", names)
        self.assertIn("add_milk", names)
        self.assertEqual(rt.ports.plant.milk_ml, 300)
        self.assertEqual(rt.ports.plant.ice_cubes, 5)
        self.assertEqual(rt.ports.plant.syrup_pumps, 2)
        self.assertEqual(summary["calls"]["nav"], 0)
        self.assertLess(names.index("add_milk"), names.index("pour_coffee"))
        self.assertLess(names.index("pour_coffee"), names.index("add_ice"))
        self.assertEqual(names[-1], "seal_lid")
        brew = next(step for step in summary["plan"] if step["id"] == "brew")
        self.assertIn("按下萃取按钮", brew["instruction"])
        self.assertNotIn("等出液停止", brew["instruction"])

    def test_dynamic_hot_sugar_free_americano_plan(self) -> None:
        rt = make_dynamic_runtime()
        summary = Orchestrator(rt).run_cup("小杯热无糖美式", "dynamic-americano")
        self.assertTrue(summary["ok"])
        names = [step["step"] for step in summary["steps"]]
        self.assertEqual(names[3:5], ["add_milk", "pour_coffee"])
        milk, coffee = summary["plan"][3:5]
        self.assertRegex(milk["instruction"], r"拿起.*打开.*牛奶.*倒入.*盖好.*奶盒.*放回.*右侧.*原位置")
        self.assertIn("奶盒", milk["completion_check"])
        self.assertIn("双手都已经离开", milk["completion_check"])
        brew = summary["plan"][2]
        self.assertIn("按下萃取按钮", brew["instruction"])
        self.assertNotIn("等出液停止", brew["instruction"])
        self.assertRegex(coffee["instruction"], r"小杯.*浓缩.*倒入.*小杯.*正前方.*指定位置")
        self.assertIn("小杯", coffee["completion_check"])
        self.assertNotIn("add_water", names)
        self.assertNotIn("add_ice", names)
        self.assertEqual(rt.ports.plant.milk_ml, 180)
        self.assertEqual(rt.ports.plant.water_ml, 0)
        self.assertEqual(rt.ports.plant.syrup_pumps, 0)

    def test_remote_vla_receives_both_drinks_rendered_instructions(self) -> None:
        from starbucks_agent.clients import VlaRemote

        for drink, sweetness in product(("美式", "拿铁"), ("", "标准糖")):
            with self.subTest(drink=drink, sweetness=sweetness):
                rt = make_dynamic_runtime(step_timeout_s=0.001)
                rt.cfg = replace(rt.cfg, request_impl_overrides={"vla": "remote"})
                remote = VlaRemote("http://unused", 1.0)
                remote.http = Mock(timeout_s=1.0)
                remote.http.get.return_value = {"state": "idle"}
                remote.http.post.return_value = {"ok": True}
                rt.ports.vla.inner = remote
                rt.ports.llm.inner.verify_completion = Mock(return_value={"completed": True})

                summary = Orchestrator(rt).run_cup(sweetness + drink, "remote-plan")
                self.assertTrue(summary["ok"], summary.get("abort_reason"))
                sent = [call.args[1] for call in remote.http.post.call_args_list if call.args[0] == "/infer"]
                expected = tabletop_actions(syrup=bool(sweetness))
                self.assertEqual([p["step"] for p in sent], expected)
                verified = [c.args[0]["step"] for c in rt.ports.llm.inner.verify_completion.call_args_list]
                expected_verified = [step for step in expected
                                     for _ in range(2 if step in {"brew", "add_milk", "pour_coffee"} else 1)]
                self.assertEqual(verified, expected_verified)
                self.assertEqual([(p["step"], p["instruction"]) for p in sent],
                                 [(s["id"], s["instruction"]) for s in summary["plan"] if s["id"] != "accept_order"])
                for payload in sent:
                    self.assertEqual(set(payload), {"step", "instruction", "request_id", "cancel_token"})

    def test_dynamic_brew_service_error_stops_without_retry(self) -> None:
        rt = make_dynamic_runtime(["brew:vla:fail:1"])
        summary = Orchestrator(rt).run_cup("中杯热美式", "dynamic-brew-fail")
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["abort_reason"], "step_fail:brew")
        brew = next(step for step in summary["steps"] if step["step"] == "brew")
        self.assertEqual(brew["attempts"], 1)
        self.assertNotIn("pour_coffee", [step["step"] for step in summary["steps"]])

    def test_debug_run_keeps_configured_workflow(self) -> None:
        cfg = Config(
            impl="mock",
            mock_latency_ms=0.0,
            workflow=("accept_order", "prepare_cup", "deliver"),
            instructions={**Config.from_env().instructions, "deliver": "把咖啡放到交付区"},
            recipes={"拿铁": {"name": "拿铁", "pumps": 2, "milk_ml": 30, "cubes": 0, "grams": 18.0}},
        )
        with patch("starbucks_agent.app.Config.from_env", return_value=cfg):
            result = run_orders({"order": "拿铁", "cups": 1})
        self.assertTrue(result["ok"])
        self.assertEqual([x["step"] for x in result["summaries"][0]["steps"]], [
            "accept_order", "prepare_cup", "deliver",
        ])


local_http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class TestHttpEntry(unittest.TestCase):
    def test_menu_default_means_no_extra_syrup(self) -> None:
        from starbucks_agent.plan import resolve_recipe

        handler = Mock(path="/api/meta")
        cfg = handler.config.return_value = Config.from_env()
        Handler.do_GET(handler)
        status, meta = handler._json.call_args.args
        self.assertEqual(status, 200)
        self.assertEqual({d["id"] for d in meta["drinks"]}, {"americano", "latte"})
        for d in meta["drinks"]:
            with self.subTest(drink=d["id"]):
                self.assertEqual(d["defaults"], {"size": "medium", "serving": "hot", "sweetness": "none"})
                order = "".join(d["labels"][k][d["defaults"][k]] for k in ("size", "serving", "sweetness")) + d["name"]
                recipe = resolve_recipe(order, None, cfg.recipes, cfg.drinks)
                self.assertEqual(recipe["pumps"], 0)
                self.assertNotIn("add_syrup", [step["id"] for step in recipe["plan_steps"]])

    def test_stop_request_is_available_while_run_and_cleanup_hold_the_lock(self) -> None:
        entered = threading.Event()
        stop_received = threading.Event()
        release_cleanup = threading.Event()

        class TestHandler(Handler):
            run_lock = threading.Lock()

            def log_message(self, fmt, *args):
                pass

        def waiting_run(payload, *, stop_event, **kwargs):
            entered.set()
            if not stop_event.wait(2):
                raise TimeoutError("test stop request was not delivered")
            stop_received.set()
            if not release_cleanup.wait(2):
                raise TimeoutError("test cleanup was not released")
            return {"ok": False, "summaries": [{"ok": False, "abort_reason": "manual_stop"}]}

        server = ThreadingHTTPServer(("127.0.0.1", 0), TestHandler)
        worker = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
        worker.start()
        base_url = f"http://127.0.0.1:{server.server_port}"

        def request(path, *, method="GET", body=None):
            req = urllib.request.Request(
                base_url + path,
                data=(body if body is not None else b'{"impl":"mock"}' if path == "/api/run" else b"") if method == "POST" else None,
                headers={"Content-Type": "application/json"}, method=method,
            )
            with local_http.open(req, timeout=4) as response:
                return response.status, json.load(response)

        try:
            with patch("starbucks_agent.app.run_orders", side_effect=waiting_run):
                with ThreadPoolExecutor(max_workers=1) as pool:
                    running = pool.submit(request, "/api/run", method="POST")
                    try:
                        self.assertTrue(entered.wait(1))
                        self.assertTrue(request("/api/status")[1]["running"])
                        status, stopped = request("/api/stop", method="POST", body=b"{}")
                        self.assertEqual(status, 200)
                        self.assertTrue(stopped["running"])
                        self.assertTrue(stopped["stopping"])
                        self.assertTrue(stop_received.wait(1))
                        current = request("/api/status")[1]
                        self.assertTrue(current["running"])
                        self.assertTrue(current["stopping"])
                        with self.assertRaises(urllib.error.HTTPError) as caught:
                            request("/api/run", method="POST")
                        with caught.exception as response:
                            self.assertEqual(response.code, 409)
                            self.assertEqual(json.load(response)["error"], "agent_busy")
                    finally:
                        release_cleanup.set()
                    status, result = running.result(timeout=2)
                    self.assertEqual(status, 200)
                    self.assertEqual(result["summaries"][0]["abort_reason"], "manual_stop")
                self.assertFalse(request("/api/status")[1]["running"])
                self.assertFalse(request("/api/stop", method="POST")[1]["running"])
        finally:
            release_cleanup.set()
            server.shutdown()
            server.server_close()
            worker.join(timeout=1)

    def test_live_step_is_visible_before_post_returns_and_result_survives_refresh(self) -> None:
        rt = make_visual_runtime()
        rt.cfg.drinks["latte"]["steps"] = rt.cfg.drinks["latte"]["steps"][:2]
        entered = threading.Event()
        release = threading.Event()

        class TestHandler(Handler):
            run_lock = threading.Lock()

            def log_message(self, fmt, *args):
                pass

        def verify(payload):
            if payload["cup"] == "cup002" and payload["step"] == "prepare_cup":
                if payload["poll_index"] == 1:
                    return {"completed": False}
                entered.set()
                release.wait(3)
            return {"completed": True}

        rt.ports.llm.inner.verify_completion = verify

        server = ThreadingHTTPServer(("127.0.0.1", 0), TestHandler)
        worker = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
        worker.start()
        base = f"http://127.0.0.1:{server.server_port}"

        def post(body=b'{"cups":2}'):
            request = urllib.request.Request(
                base + "/api/run", data=body, headers={"Content-Type": "application/json"}
            )
            with local_http.open(request, timeout=4) as response:
                return response.status, json.load(response)

        def status(query=""):
            with local_http.open(base + "/api/status" + query, timeout=2) as response:
                return json.load(response)

        try:
            with patch("starbucks_agent.app._run_config", return_value=rt.cfg), \
                    patch("starbucks_agent.clients.build_ports", return_value=rt.ports):
                with ThreadPoolExecutor(max_workers=1) as pool:
                    first = pool.submit(post)
                    try:
                        self.assertTrue(entered.wait(2), "second cup did not reach visual verification")
                        snapshot = status()
                        progress = snapshot["progress"]
                        self.assertTrue(snapshot["running"])
                        self.assertIsNone(snapshot.get("result"))
                        self.assertEqual((progress["cup_number"], progress["cups"]), (2, 2))
                        self.assertEqual(progress["phase"], "verifying")
                        self.assertEqual(progress["steps"][progress["step_index"]]["id"], "prepare_cup")
                        self.assertEqual(progress["steps"][0]["verdict"], "pass")
                        self.assertEqual((progress["polls"], progress["last_poll"]), (2, "incomplete"))
                        self.assertNotIn("mock://front", json.dumps(snapshot))
                        with self.assertRaises(urllib.error.HTTPError) as caught:
                            post()
                        self.assertEqual(caught.exception.code, 409)
                        with caught.exception as response:
                            self.assertEqual(json.load(response)["error"], "agent_busy")
                        self.assertEqual(status()["run_id"], snapshot["run_id"])
                    finally:
                        release.set()
                    code, result = first.result(timeout=2)
                    self.assertEqual(code, 200)
                    self.assertTrue(result["ok"])
                restored = status()
                self.assertFalse(restored["running"])
                self.assertEqual(restored["result"], result)
                self.assertNotIn("mock://front", json.dumps(restored))
                self.assertNotIn("result", status("?known_result=" + snapshot["run_id"]))
                self.assertEqual(post()[0], 200)
                self.assertNotEqual(status()["run_id"], snapshot["run_id"])
                with self.assertRaises(urllib.error.HTTPError) as error:
                    post(b'{"cups":"invalid"}')
                with error.exception as response:
                    self.assertEqual(response.code, 400)
                    self.assertEqual(status()["result"], json.load(response))
        finally:
            release.set()
            server.shutdown()
            server.server_close()
            worker.join(timeout=1)


class TeleopStartupTest(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux"), "工作站使用 Linux")
    def test_page_links_follow_available_interfaces(self):
        import errno
        from services import workstation

        hosts = {"lan": "192.168.0.3", "wifi": "172.16.16.216"}
        for online in (True, False):
            with self.subTest(online=online), patch.object(workstation, "PAGE_HOSTS", hosts), \
                    patch.object(workstation.socket, "socket") as sock, patch.object(workstation, "ensure") as ensure, \
                    redirect_stdout(io.StringIO()) as output:
                if not online:
                    sock.return_value.__enter__.return_value.bind.side_effect = OSError(errno.EADDRNOTAVAIL, "offline")
                workstation.start_pages()
                names = [call.args[0] for call in ensure.call_args_list]
                self.assertEqual(names, ["lan", "wifi"] if online else ["lan"])
                for name, ip in hosts.items():
                    for port in (workstation.PORT, workstation.PREVIEW_PORT):
                        self.assertEqual(f"http://{ip}:{port}/" in output.getvalue(), name in names)

    def test_exit_signal_respects_order_lock(self):
        with patch.object(Handler, "run_lock", threading.Lock()) as lock:
            with lock:
                _exit_if_idle(None, None)
            with self.assertRaises(SystemExit):
                _exit_if_idle(None, None)
            self.assertTrue(lock.locked())
            lock.release()

    @unittest.skipUnless(sys.platform.startswith("linux"), "工作站使用 Linux")
    def test_stop_requires_idle_agent_and_vla(self):
        from services import workstation
        idle_agent = {"ok": True, "running": False, "stopping": False}
        idle_vla = {"state": "idle", "task_status": "idle"}
        idle_nav = {"state": "ready"}
        for agent, vla, nav in (
            ({**idle_agent, "running": True}, idle_vla, idle_nav),
            ({}, idle_vla, idle_nav),
            (idle_agent, {"state": "inferencing"}, idle_nav),
            (idle_agent, {}, idle_nav),
            (idle_agent, idle_vla, {"state": "navigating"}),
        ):
            with self.subTest(agent=agent, vla=vla, nav=nav), patch.object(workstation, "owner", return_value=123), \
                    patch.object(workstation, "status", side_effect={"agent": agent, "vla": vla, "nav": nav}.__getitem__), \
                    patch.object(workstation, "terminate") as terminate, patch.object(workstation, "camera_command") as camera:
                with self.assertRaises(RuntimeError):
                    workstation.stop()
                terminate.assert_not_called()
                camera.assert_not_called()

    @unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("ss"), "工作站使用 Linux ss")
    def test_foreign_listener_is_refused(self):
        from services import workstation
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            with patch.dict(workstation.PORTS, {"vla": [listener.getsockname()]}):
                with self.assertRaises(RuntimeError):
                    workstation.owner("vla")

    def test_camera_timeout_reports_configured_endpoint_and_model(self):
        base = Config()
        cfg = replace(base, impl="remote", navigation_enabled=False, drinks={"latte": {}},
                      endpoints=replace(base.endpoints, camera="http://orin:8003/"),
                      llm_model="test-vision", llm_api_key="example-secret")
        replies = [io.BytesIO(b'{"state":"idle"}'), TimeoutError("timed out")]
        out, err = io.StringIO(), io.StringIO()
        with patch("starbucks_agent.clients.open_robot_url", side_effect=replies) as read, \
                redirect_stdout(out), redirect_stderr(err):
            self.assertFalse(check_teleop(cfg))
        self.assertEqual(read.call_count, 2)
        self.assertIn("http://orin:8003/frame?camera=head", err.getvalue())
        self.assertIn("timed out", err.getvalue())
        self.assertNotIn("Windows", err.getvalue())
        self.assertIn("test-vision", out.getvalue())
        self.assertNotIn(cfg.llm_api_key, out.getvalue() + err.getvalue())

    def test_stale_or_missing_camera_and_busy_stub_block_start(self):
        cfg = replace(Config(), impl="remote", camera_views=("head",), llm_api_key="test",
                      navigation_enabled=False, drinks={"latte": {}})
        for state, stamps, keys, expected in [
            ("idle", [1, 2], ["head"], True), ("idle", [1, 1], ["head"], False),
            ("idle", [1, 2], ["torso"], False), ("inferencing", [1, 2], ["head"], False),
        ]:
            def get(url, timeout):
                if url.endswith('/status'):
                    body = {"state": state}
                else:
                    self.assertTrue(url.endswith('/frame?camera=head'))
                    body = {"observation": {"images": {k: "data:image/jpeg;base64,/9j/2Q==" for k in keys},
                                            "timestamp_ms": stamps.pop(0)}}
                return io.BytesIO(json.dumps(body).encode())

            with self.subTest(state=state, stamps=list(stamps), keys=keys), \
                    patch('starbucks_agent.clients.open_robot_url', side_effect=get), patch('time.sleep'), \
                    redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                self.assertEqual(check_teleop(cfg), expected)


class TestLlmPreflightRegression(unittest.TestCase):
    secret = "test-private-key"

    def check_with_ready_devices(self, llm_url=None):
        cfg = Config(impl="remote", navigation_enabled=False, drinks={"latte": {}}, llm_api_key=self.secret)
        if llm_url is not None:
            cfg = replace(cfg, endpoints=replace(cfg.endpoints, llm=llm_url))
        replies = [io.BytesIO(b'{"state":"idle"}')]
        for stamp in (1, 2):
            obs = {"images": {"head": "data:image/jpeg;base64,/9j/2Q=="}, "timestamp_ms": stamp}
            replies.append(io.BytesIO(json.dumps({"observation": obs}).encode()))
        out, err = io.StringIO(), io.StringIO()
        with patch("starbucks_agent.clients.open_robot_url", side_effect=replies), patch("time.sleep"), \
                redirect_stdout(out), redirect_stderr(err):
            ready = check_teleop(cfg)
        self.assertNotIn(self.secret, out.getvalue() + err.getvalue())
        return ready, err.getvalue()

    def test_invalid_environment_proxy_does_not_prevent_offline_client_check(self):
        import httpx

        proxy = "http://127.0.0.1:9"
        proxy_env = {"http_proxy": proxy, "https_proxy": proxy, "no_proxy": "[::1]"}
        with patch.dict("os.environ", proxy_env), \
                patch.object(httpx.Client, "close", autospec=True, side_effect=httpx.Client.close) as close, \
                patch.object(httpx.Client, "send", side_effect=AssertionError("unexpected model request")) as send:
            ready, errors = self.check_with_ready_devices()
        self.assertTrue(ready, errors)
        send.assert_not_called()
        close.assert_called_once()
        self.assertTrue(close.call_args.args[0].is_closed)

    def test_invalid_model_port_blocked_before_first_order(self):
        ready, errors = self.check_with_ready_devices(f"https://example.test:{self.secret}/v1")
        self.assertFalse(ready)
        self.assertIn("端口", errors)

    def test_local_client_error_blocks_preflight_without_disclosing_key(self):
        with patch("httpx.Client", side_effect=ImportError("socksio " + self.secret)):
            ready, errors = self.check_with_ready_devices()
        self.assertFalse(ready)
        self.assertIn("视觉模型客户端", errors)
        self.assertIn("socksio", errors)

    def test_order_failure_matches_safe_server_diagnostic_by_run_id(self):
        class TestHandler(Handler):
            run_lock = threading.Lock()

        def fail_order(*args, **kwargs):
            try:
                raise ImportError("socksio " + self.secret)
            except ImportError as cause:
                raise RuntimeError("Bearer " + self.secret) from cause

        handler = TestHandler.__new__(TestHandler)
        handler.path = "/api/run"
        handler.headers = {"Content-Length": "2"}
        handler.rfile = io.BytesIO(b"{}")
        handler._json = Mock()
        with patch("starbucks_agent.app.run_orders", side_effect=fail_order), redirect_stderr(io.StringIO()) as log:
            handler.do_POST()
        code, response = handler._json.call_args.args
        status = TestHandler.run_status()
        self.assertEqual(code, 400)
        self.assertEqual(response, status["result"])
        self.assertEqual(response["run_id"], status["run_id"])
        self.assertIn(response["run_id"], response["error"])
        self.assertIn("run_id=" + response["run_id"], log.getvalue())
        self.assertIn("fail_order", log.getvalue())
        self.assertIn("ImportError", log.getvalue())
        self.assertNotIn(self.secret, json.dumps(status) + log.getvalue())


class TestNavigationContract(unittest.TestCase):
    """覆盖 4+1 导航 HTTP 协议（含 POST /move_relative）、未落点起航与手动停止。"""

    def test_nav_remote_parses_poses_null_fields_409_busy_and_move_relative(self) -> None:
        from starbucks_agent.clients import NavRemote
        from starbucks_agent.state import NavGoal, NavRelativeMove

        class FakeNavHttp:
            timeout_s = 5.0

            def __init__(self) -> None:
                self.calls: list[tuple[str, str, object]] = []
                self.get_replies: dict[str, object] = {}
                self.post_replies: list[object] = []

            def get(self, path: str, **kwargs):
                self.calls.append(("GET", path, kwargs))
                reply = self.get_replies[path]
                return reply() if callable(reply) else reply

            def post(self, path: str, payload: dict, **kwargs):
                self.calls.append(("POST", path, dict(payload)))
                reply = self.post_replies.pop(0)
                if isinstance(reply, BaseException):
                    raise reply
                return reply

        http = FakeNavHttp()
        nav = NavRemote("http://unused:8002", 5.0)
        nav.http = http

        http.get_replies["/status"] = {
            "state": "ready", "location": None, "request_id": None, "error": None,
            "meta": {"capabilities": ["go_to", "move_relative", "cancel"]},
        }
        st = nav.status()
        self.assertEqual(st.state, "ready")
        self.assertEqual(st.location, "")
        self.assertEqual(st.request_id, "")
        self.assertIn("move_relative", st.meta["capabilities"])

        http.get_replies["/location"] = {
            "ok": True, "station": None,
            "pose": {"x": 0.6, "y": -0.25, "yaw_rad": 0.15},
            "error": None,
        }
        loc = nav.current_location()
        self.assertTrue(loc.ok)
        self.assertEqual(loc.station, "")
        self.assertEqual(loc.pose, [0.6, -0.25, 0.15])

        http.post_replies.append({"ok": True, "pose": [0.6, 0.0, 0.0]})
        missing = nav.go_to(NavGoal(step="brew", station="coffee_machine"))
        self.assertTrue(missing.ok)
        self.assertEqual(missing.station, "")
        self.assertEqual(missing.pose, [0.6, 0.0, 0.0])

        busy_body = json.dumps({
            "ok": False, "request_id": "nav-busy", "station": "cup_station",
            "pose": {"x": 0.0, "y": 0.0, "yaw_rad": 0.0},
            "error": "navigation_busy", "meta": {"failure_case": "service_busy"},
        }).encode("utf-8")
        http.post_replies.append(
            urllib.error.HTTPError("http://unused:8002/go_to", 409, "Conflict", {}, io.BytesIO(busy_body))
        )
        busy = nav.go_to(NavGoal(step="brew", station="coffee_machine", request_id="nav-busy"))
        self.assertFalse(busy.ok)
        self.assertEqual(busy.error, "navigation_busy")
        self.assertEqual(busy.meta.get("failure_case"), "service_busy")
        self.assertNotIn("/cancel", [path for _, path, _ in http.calls])

        http.post_replies.append({
            "ok": True, "request_id": "rel-1", "station": "",
            "pose": [0.08, -0.05, 0.0349],
            "delta": {"forward_m": 0.08, "left_m": -0.05, "turn_deg": 2.0},
            "error": None,
        })
        moved = nav.move_relative(NavRelativeMove(
            step="adjust", forward_m=0.08, left_m=-0.05, turn_deg=2.0, request_id="rel-1",
        ))
        self.assertTrue(moved.ok)
        self.assertEqual(moved.pose, [0.08, -0.05, 0.0349])
        self.assertEqual(moved.meta["delta"]["forward_m"], 0.08)
        last_method, last_path, last_payload = http.calls[-1]
        self.assertEqual((last_method, last_path), ("POST", "/move_relative"))
        self.assertEqual(last_payload["forward_m"], 0.08)
        self.assertEqual(last_payload["left_m"], -0.05)
        self.assertEqual(last_payload["turn_deg"], 2.0)

    def test_nav_remote_go_to_respects_goal_timeout_and_pose_edge_cases(self) -> None:
        from starbucks_agent.clients import NavRemote, _normalize_pose
        from starbucks_agent.state import NavGoal

        captured: list[tuple[dict, float | None]] = []

        class CaptureHttp:
            timeout_s = 5.0

            def post(self, path, payload, **kwargs):
                captured.append((dict(payload), kwargs.get("timeout_s")))
                return {"ok": True, "station": "coffee_machine", "pose": {"x": 0.6, "y": 0.0, "yaw_rad": None, "yaw": 0.25}}

        nav = NavRemote("http://unused:8002", 5.0)
        nav.http = CaptureHttp()
        res = nav.go_to(NavGoal(step="brew", station="coffee_machine", timeout_s=18.0))
        self.assertTrue(res.ok)
        self.assertEqual(res.pose, [0.6, 0.0, 0.25])
        payload, sock_timeout = captured[0]
        self.assertIsNotNone(sock_timeout)
        self.assertGreater(sock_timeout, 15.0)
        self.assertLessEqual(sock_timeout, 18.5)
        self.assertGreater(payload["deadline_ms"], int(time.time() * 1000) + 14_000)
        self.assertEqual(_normalize_pose({"x": True, "y": 0.0}), [])
        self.assertEqual(_normalize_pose({"x": 0.5, "y": 0.2, "yaw_rad": None, "yaw": 0.1}), [0.5, 0.2, 0.1])

    def test_nav_mock_sequential_move_relative_and_env_override(self) -> None:
        from starbucks_agent.mock import FaultPlan, MockPlant, NavMock
        from starbucks_agent.state import NavRelativeMove

        with patch.dict("os.environ", {"COFFEE_NAVIGATION_ENABLED": "true"}):
            self.assertTrue(Config.from_env().navigation_enabled)
        prod = Config.from_env()
        self.assertFalse(prod.navigation_enabled)
        self.assertEqual(prod.impl_for("nav"), "mock")

        plant = MockPlant()
        nav = NavMock(plant, FaultPlan(), latency_ms=0.0)
        # 先左转 45°，再前进 0.2m，再拒绝超限移动。
        r1 = nav.move_relative(NavRelativeMove(step="turn", turn_deg=45.0))
        self.assertTrue(r1.ok)
        r2 = nav.move_relative(NavRelativeMove(step="move", forward_m=0.20))
        self.assertTrue(r2.ok)
        self.assertAlmostEqual(r2.pose[0], 0.20 * (2 ** 0.5) / 2, places=4)
        self.assertAlmostEqual(r2.pose[1], 0.20 * (2 ** 0.5) / 2, places=4)
        bad = nav.move_relative(NavRelativeMove(step="bad", forward_m=0.55))
        self.assertFalse(bad.ok)
        self.assertEqual(bad.error, "relative_limit_exceeded")

    def test_unlabeled_starting_location_navigates_directly_with_recovery_disabled(self) -> None:
        from starbucks_agent.state import NavResult

        rt = make_dynamic_runtime()
        rt.cfg = replace(
            rt.cfg,
            navigation_enabled=True,
            recovery_enabled=False,
            stations={
                "coffee_table": {"name": "咖啡制作桌", "pose": [0.0, 0.0, 0.0]},
                "handoff": {"name": "出杯区", "pose": [0.6, 0.4, 0.0]},
            },
        )
        rt.cfg.drinks["latte"]["steps"][-1]["station"] = "handoff"
        rt.ports.plant.station = ""
        first_call = {"done": False}
        orig_loc = rt.ports.nav.inner.current_location

        def initial_unlabeled(timeout_s=None):
            if not first_call["done"]:
                first_call["done"] = True
                return NavResult(ok=True, station="", pose=[0.2, 0.1, 0.0])
            return orig_loc(timeout_s)

        rt.ports.nav.inner.current_location = initial_unlabeled
        phases: list[str] = []
        summary = Orchestrator(rt, on_progress=lambda snap: phases.append(snap["phase"])).run_cup(
            "热拿铁", "unlabeled-start"
        )
        self.assertTrue(summary["ok"], summary.get("abort_reason"))
        self.assertEqual(
            [(req.step, req.station) for req in rt.ports.nav.inner.requests],
            [("prepare_cup", "coffee_table"), ("seal_lid", "handoff")],
        )
        self.assertEqual(phases.count("navigating"), 2)

    def test_manual_stop_during_navigation_cancels_and_aborts_cleanly(self) -> None:
        from starbucks_agent.state import NavResult

        rt = make_dynamic_runtime()
        rt.cfg = replace(
            rt.cfg,
            navigation_enabled=True,
            recovery_enabled=False,
            nav_timeout_s=2.0,
        )
        entered = threading.Event()
        release = threading.Event()
        seen_ids: list[str] = []

        def slow_go_to(goal):
            seen_ids.append(goal.request_id)
            entered.set()
            release.wait(2.0)
            return NavResult(ok=False, request_id=goal.request_id, station="", error="cancelled")

        rt.ports.nav.inner.go_to = slow_go_to
        summaries: list[dict] = []
        worker = threading.Thread(
            target=lambda: summaries.append(Orchestrator(rt).run_cup("热拿铁", "nav-stop")),
            daemon=True,
        )
        worker.start()
        try:
            self.assertTrue(entered.wait(1.0), "navigation did not start")
            rt.stop_event.set()
            worker.join(timeout=2.0)
        finally:
            release.set()
        self.assertFalse(worker.is_alive())
        self.assertEqual(summaries[0]["abort_reason"], "manual_stop")
        step = summaries[0]["steps"][-1]
        self.assertEqual(step["error"], "manual_stop")
        self.assertEqual(step["verdict"], "unknown")
        self.assertNotIn("gpt:manual", step["degraded"])
        self.assertEqual(len(seen_ids), 1)
        self.assertIn(seen_ids[0], rt.ports.nav.inner._cancelled)

    def test_web_nav_proxy_endpoints_status_move_relative_and_cancel(self) -> None:
        from starbucks_agent.state import NavResult, RobotStatus

        class FakeNav:
            def __init__(self) -> None:
                self.moves = []
                self.cancels = []

            def status(self, timeout_s=None):
                return RobotStatus(
                    state="ready", location="",
                    meta={"dry_run": True, "capabilities": ["go_to", "move_relative", "cancel"]},
                )

            def current_location(self, timeout_s=None):
                return NavResult(ok=True, station="", pose=[0.1, -0.05, 0.0])

            def move_relative(self, move):
                self.moves.append(move)
                return NavResult(
                    ok=True, request_id="rel-web", station="", pose=[0.15, -0.05, 0.0],
                    latency_ms=12.3, meta={"delta": {"forward_m": move.forward_m, "left_m": move.left_m, "turn_deg": move.turn_deg}},
                )

            def cancel(self, request_id="", cancel_token=""):
                self.cancels.append(request_id)
                return True

        fake = FakeNav()

        def make_handler(path: str, body: bytes = b""):
            h = Handler.__new__(Handler)
            h.path = path
            h.headers = {"Content-Length": str(len(body))}
            h.rfile = io.BytesIO(body)
            h._json = Mock()
            return h

        with patch("starbucks_agent.clients.NavRemote", return_value=fake):
            h_status = make_handler("/api/nav/status")
            h_status.do_GET()
            code, payload = h_status._json.call_args.args
            self.assertEqual(code, 200)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["pose"], [0.1, -0.05, 0.0])
            self.assertTrue(payload["dry_run"])

            h_zero = make_handler("/api/nav/move_relative", b'{"forward_m":0,"left_m":0,"turn_deg":0}')
            h_zero.do_POST()
            self.assertEqual(h_zero._json.call_args.args[0], 400)

            h_move = make_handler("/api/nav/move_relative", b'{"forward_m":0.05,"left_m":0,"turn_deg":0}')
            h_move.do_POST()
            code, payload = h_move._json.call_args.args
            self.assertEqual(code, 200)
            self.assertTrue(payload["ok"])
            self.assertEqual(fake.moves[0].forward_m, 0.05)

            with Handler.run_lock:
                h_busy = make_handler("/api/nav/move_relative", b'{"forward_m":0.05}')
                h_busy.do_POST()
                self.assertEqual(h_busy._json.call_args.args[0], 409)

                # 急停绝不被订单锁阻塞。
                h_cancel = make_handler("/api/nav/cancel", b"{}")
                h_cancel.do_POST()
                self.assertEqual(h_cancel._json.call_args.args[0], 200)
                self.assertEqual(len(fake.cancels), 1)

    def test_web_nav_proxy_scene_origin_speed_places_routes_zones_and_go_to(self) -> None:
        calls: list[tuple[str, str, object]] = []

        def fake_proxy(self, method, path, payload=None, *, timeout_s=None):
            calls.append((method, path, payload))
            return 200, {"ok": True, "path": path, "payload": payload}

        def make_handler(path: str, body: bytes = b""):
            h = Handler.__new__(Handler)
            h.path = path
            h.headers = {"Content-Length": str(len(body))}
            h.rfile = io.BytesIO(body)
            h._json = Mock()
            return h

        with patch.object(Handler, "_nav_proxy", fake_proxy):
            h_scene = make_handler("/api/nav/scene")
            h_scene.do_GET()
            self.assertEqual(h_scene._json.call_args.args[0], 200)
            self.assertEqual(calls[-1][:2], ("GET", "/scene"))

            h_orig_set = make_handler("/api/nav/origin", b'{"action":"set"}')
            h_orig_set.do_POST()
            self.assertEqual(calls[-1][:2], ("POST", "/origin/set"))

            h_orig_reset = make_handler("/api/nav/origin", b'{"action":"reset"}')
            h_orig_reset.do_POST()
            self.assertEqual(calls[-1][:2], ("POST", "/origin/reset"))

            h_spd = make_handler("/api/nav/speed", b'{"linear_mps":0.1,"angular_deg_s":10}')
            h_spd.do_POST()
            self.assertEqual(calls[-1][:2], ("POST", "/speed"))

            for action, expected_path in (
                ("save", "/places/save"),
                ("save_at", "/places/save-at"),
                ("rename", "/places/rename"),
                ("delete", "/places/delete"),
            ):
                h_pl = make_handler("/api/nav/places", json.dumps({"action": action, "name": "A"}).encode())
                h_pl.do_POST()
                self.assertEqual(h_pl._json.call_args.args[0], 200)
                self.assertEqual(calls[-1][:2], ("POST", expected_path))

            h_bad_pl = make_handler("/api/nav/places", b'{"action":"unknown"}')
            h_bad_pl.do_POST()
            self.assertEqual(h_bad_pl._json.call_args.args[0], 400)

            h_rt = make_handler("/api/nav/routes", b'{"action":"save","waypoints":["A","B"]}')
            h_rt.do_POST()
            self.assertEqual(calls[-1][:2], ("POST", "/routes/save"))

            h_zn = make_handler("/api/nav/zones", b'{"action":"delete","id":"zn-1"}')
            h_zn.do_POST()
            self.assertEqual(calls[-1][:2], ("POST", "/zones/delete"))

            h_go = make_handler("/api/nav/go_to", b'{"station":"C","waypoints":["B","C"]}')
            h_go.do_POST()
            self.assertEqual(h_go._json.call_args.args[0], 200)
            self.assertEqual(calls[-1][:2], ("POST", "/go_to"))
            self.assertEqual(calls[-1][2]["waypoints"], ["B", "C"])

            with Handler.run_lock:
                for locked_path, locked_body in (
                    ("/api/nav/go_to", b'{"station":"C"}'),
                    ("/api/nav/origin", b'{"action":"set"}'),
                    ("/api/nav/speed", b'{"linear_mps":0.1}'),
                ):
                    h_busy = make_handler(locked_path, locked_body)
                    h_busy.do_POST()
                    self.assertEqual(h_busy._json.call_args.args[0], 409)

    def test_camera_image_proxy_supports_head_torso_and_rejects_invalid_view(self) -> None:
        class FakeResp(io.BytesIO):
            headers = {"Content-Type": "image/jpeg"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def make_get(path: str):
            h = Handler.__new__(Handler)
            h.path = path
            h.headers = {}
            h.wfile = io.BytesIO()
            h._json = Mock()
            h.send_response = Mock()
            h.send_header = Mock()
            h.end_headers = Mock()
            return h

        seen_urls: list[str] = []

        def fake_open(url, timeout=None):
            seen_urls.append(str(url))
            return FakeResp(b"\xff\xd8\xff\xd9")

        with patch("starbucks_agent.clients.open_robot_url", side_effect=fake_open):
            for view in ("head", "torso"):
                h = make_get(f"/api/camera/image.jpg?camera={view}&t=123")
                h.do_GET()
                h.send_response.assert_called_once_with(200)
                self.assertEqual(h.wfile.getvalue(), b"\xff\xd8\xff\xd9")
                self.assertTrue(seen_urls[-1].endswith(f"/image.jpg?camera={view}"))

            h_bad = make_get("/api/camera/image.jpg?camera=evil")
            h_bad.do_GET()
            self.assertEqual(h_bad._json.call_args.args[0], 400)

        with patch("starbucks_agent.clients.open_robot_url", side_effect=OSError("offline")):
            h_off = make_get("/api/camera/image.jpg?camera=torso")
            h_off.do_GET()
            self.assertEqual(h_off._json.call_args.args[0], 503)


if __name__ == "__main__":
    unittest.main()

