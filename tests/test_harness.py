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
from starbucks_agent.app import Handler, OrderScheduler, _exit_if_idle, check_teleop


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


def make_dynamic_runtime(injects: list[str] | None = None, *, step_timeout_s: float | None = None) -> Runtime:
    base = Config.from_env()
    drinks = deepcopy(base.drinks)
    # 视觉测试仅缩短动作等待，保持实际饮品步骤和完成判据。
    if step_timeout_s is not None:
        for drink in drinks.values():
            for step in drink["steps"]:
                step["timeout_s"] = step_timeout_s
                if "stillness_interval_s" in step:
                    step["stillness_interval_s"] = step_timeout_s
    cfg = Config(
        impl="mock",
        mock_latency_ms=0.0,
        stations=base.stations,
        recipes=base.recipes,
        scene=base.scene,
        navigation_enabled=base.navigation_enabled,
        instructions=dict(base.instructions),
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
    # 借用美式前 3 步（accept_order / prepare_cup / brew）作为双动作视觉夹具，不受拿铁导航联调流程影响。
    rt.cfg.drinks["latte"]["steps"] = deepcopy(rt.cfg.drinks["americano"]["steps"][:3])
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
        for drink, (sweetness, pumps) in product(("美式",), variants):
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
        steps[:] = [steps[-1], {"id": "seal_lid", "timeout_s": 20, "visual_history": True}]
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
            return {"completed": p["step"] == "seal_lid" or p["poll_index"] == 6}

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

    def test_missing_plan_aborts_without_robot_calls(self) -> None:
        rt = make_dynamic_runtime()
        rt.cfg = replace(rt.cfg, drinks={}, recipes={"拿铁": {"name": "拿铁"}})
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
                summary = Orchestrator(rt).run_cup("美式", "bad-instruction")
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
        summary = Orchestrator(rt).run_cup("大杯冰美式", "single-table")
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["calls"]["nav"], 0)
        self.assertEqual(summary["steps"][0]["station"], "")
        self.assertEqual({step["station"] for step in summary["steps"][1:]}, {"coffee_table"})

    def test_future_station_override_can_enable_navigation(self) -> None:
        rt = make_dynamic_runtime()
        rt.cfg = replace(rt.cfg, navigation_enabled=True,
                         stations={"coffee_table": {"name": "咖啡制作桌", "pose": [0.0, 0.0, 0.0]},
                                   "ice_room": {"name": "冰块间", "pose": [1.0, 0.0, 0.0]}})
        ice = next(step for step in rt.cfg.drinks["americano"]["steps"] if step["id"] == "add_ice")
        ice["station"] = "ice_room"
        targets = []
        go_to = rt.ports.nav.inner.go_to

        def capture_goal(goal):
            targets.append((goal.step, goal.station))
            return go_to(goal)

        rt.ports.nav.inner.go_to = capture_goal
        summary = Orchestrator(rt).run_cup("冰美式", "expanded-scene")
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
        summary = Orchestrator(rt).run_cup("热美式", "remote-measure")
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
        summary = Orchestrator(rt).run_cup("热美式", "remote-retry-visual")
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

    def test_dynamic_plan_controls_instruction_order(self) -> None:
        """LLM 只识别选项；执行顺序和 instruction 来自 YAML plan/config。"""
        rt = make_dynamic_runtime()
        summary = Orchestrator(rt).run_cup("大杯冰五分糖美式", "instruction-1")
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
                    if drink_id == "latte":
                        self.assertEqual(steps, ["accept_order", "prepare_cup", "navigate_to", "navigate_to"])
                        continue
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
            summary = Orchestrator(rt).run_cup("美式", "budget-exceeded")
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

    def test_unknown_order_aborts(self) -> None:
        summary = Orchestrator(make_dynamic_runtime()).run_cup("未知饮品", "unknown-order")
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["abort_reason"], "recipe_not_found")


class TestPortContract(unittest.TestCase):
    """检查核心远端接口契约、视觉验收聚合与饮品配方解析。"""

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
        self.assertTrue(cfg.recovery_enabled)
        self.assertEqual(cfg.failure_detection_mode, "active")
        self.assertEqual(cfg.recipes, {})
        self.assertIsNone(cfg.scene["stations"]["coffee_table"]["pose"])
        self.assertEqual(cfg.scene["scene"]["waypoints_file"], "../data/quick_maps/waypoints.json")
        self.assertTrue(cfg.navigation_enabled)
        for port in ("nav", "vla", "camera", "llm"):
            self.assertEqual(cfg.impl_for(port), "remote")
        self.assertTrue(cfg.llm_model.strip())
        self.assertEqual(set(cfg.drinks), {"americano", "latte"})
        self.assertEqual(cfg.camera_views, ("head",))
        self.assertEqual(cfg.default_failure_cases, ("object_dropped",))
        self.assertIn("object_dropped", cfg.recovery)
        self.assertEqual(cfg.recovery["object_dropped"]["confirm_polls"], 2)
        self.assertEqual(cfg.recovery["object_dropped"]["default_action"], "manual")
        with patch.dict("os.environ", {"COFFEE_RECOVERY_ENABLED": "false", "COFFEE_FAILURE_DETECTION_MODE": "off"}):
            off_cfg = Config.from_env()
            self.assertFalse(off_cfg.recovery_enabled)
            self.assertEqual(off_cfg.failure_detection_mode, "off")
            self.assertEqual(off_cfg.recovery, {})
        # 验证网页地图 waypoints.json 作为唯一点位源：新增、更新、删除实时同步到 cfg.stations。
        with scratch_directory() as folder:
            wp_file = folder / "waypoints.json"
            wp_file.write_text(json.dumps({
                "原点": {"x": 0.0, "y": 0.0, "yaw_rad": 0.0},
                "制冰机": {"x": 0.0, "y": -0.3, "yaw_rad": 0.0},
            }, ensure_ascii=False), encoding="utf-8")
            with patch.dict("os.environ", {"COFFEE_WAYPOINTS_FILE": str(wp_file)}):
                loaded = Config.from_env()
                self.assertEqual(loaded.stations["制冰机"]["pose"], [0.0, -0.3, 0.0])
                self.assertEqual(loaded.stations["原点"]["pose"], [0.0, 0.0, 0.0])
                self.assertIsNone(loaded.stations["coffee_table"]["pose"])
            wp_file.write_text(json.dumps({"原点": {"x": 0.0, "y": 0.0, "yaw_rad": 0.0}}, ensure_ascii=False), encoding="utf-8")
            with patch.dict("os.environ", {"COFFEE_WAYPOINTS_FILE": str(wp_file)}):
                after_del = Config.from_env()
                self.assertNotIn("制冰机", after_del.stations)
                self.assertIn("原点", after_del.stations)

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
                        "navigate_to": 1.0,
                    }[step["id"]]
                    self.assertEqual(step["timeout_s"], expected_timeout)
                    if step["id"] == "navigate_to" and not step.get("stillness_check"):
                        self.assertEqual(step.get("station"), "原点")
                        self.assertEqual(step.get("pre_wait_s"), 3.0)
                        continue
                    expected_confirmations = (
                        2 if step["id"] in {"brew", "add_milk", "pour_coffee", "navigate_to"}
                        else 1
                    )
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

    def test_visual_api_normalizes_criteria_checks_and_missing_head(self) -> None:
        llm = LlmRemote("http://unused", 1.0)
        llm.http.close()
        llm.http = Mock()
        criteria = {"cup_placed": "杯子已放稳", "hands_clear": "双手已离开"}
        payload = {
            "instruction": "取杯贴标",
            "completion_check": "杯子放稳且双手离开",
            "completion_criteria": criteria,
            "observation": {"images": {"head": "data:image/jpeg;base64,AA=="}},
        }
        cases = [
            ('{"checks":{"cup_placed":true,"hands_clear":true},"completed":true,"reason":"已完成"}', True),
            ('{"checks":{"cup_placed":true,"hands_clear":false},"completed":true,"reason":"手未松"}', False),
            ('{"checks":{"cup_placed":true,"hands_clear":true},"completed":"false","reason":"未稳"}', False),
            ('{"checks":{"cup_placed":true},"completed":true}', False),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                llm.http.post.return_value = {"choices": [{"message": {"content": raw}}]}
                self.assertEqual(llm.verify_completion(payload)["completed"], expected)
        # 仅有 torso 缺 head 时应归类为 camera_image_unavailable，而不是 llm_unavailable。
        torso_only = {**payload, "observation": {"images": {"torso": "data:image/jpeg;base64,AA=="}}}
        self.assertEqual(llm.verify_completion(torso_only), {"completed": False, "reason": "camera_image_unavailable"})
        llm.close()

    def test_sensitive_steps_require_two_new_visual_confirmations(self) -> None:
        # 视觉模型每次都立即返回 completed=True，仍必须连续两张不同时间戳的新帧才放行。
        rt = make_dynamic_runtime(step_timeout_s=0.001)
        rt.cfg = replace(rt.cfg, request_impl_overrides={"vla": "remote"})
        from starbucks_agent.state import VlaResult

        def running_infer(req):
            rt.ports.vla.inner.requests.append(req)
            return VlaResult(ok=True, request_id=req.request_id, meta={"task_status": "running"})

        rt.ports.vla.inner.infer = running_infer
        rt.ports.llm.inner.verify_completion = Mock(return_value={"completed": True})
        summary = Orchestrator(rt).run_cup("热美式", "confirmation-guard")
        self.assertTrue(summary["ok"])
        polls_by_step = {item["step"]: item["completion_polls"] for item in summary["steps"]}
        self.assertEqual(polls_by_step["prepare_cup"], 1)
        self.assertEqual(polls_by_step["brew"], 2)
        self.assertEqual(polls_by_step["add_milk"], 2)
        self.assertEqual(polls_by_step["pour_coffee"], 2)
        self.assertEqual(polls_by_step["seal_lid"], 1)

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
        # 未知杯型自动回落到默认中杯；「不要冰拿铁」不再误命中「冰」。
        fallback_size = resolve_recipe("拿铁", {"drink_id": "latte", "size": "grande"}, cfg.recipes, cfg.drinks)
        self.assertEqual(fallback_size["size"], "medium")
        self.assertEqual(fallback_size["milk_ml"], 240)
        no_ice = resolve_recipe("不要冰拿铁", None, cfg.recipes, cfg.drinks)
        self.assertEqual(no_ice["serving"], "none")
        self.assertEqual(no_ice["cubes"], 0)
        self.assertNotIn("add_ice", [s["id"] for s in no_ice["plan_steps"]])

    def test_extra_syrup_requires_a_supported_customer_selection(self) -> None:
        from starbucks_agent.plan import resolve_recipe

        cfg = Config.from_env()
        cases = [
            ("大杯拿铁", "standard", "none"),
            ("拿铁不另外加糖", "standard", "none"),
            ("拿铁不额外加糖", "standard", "none"),
            ("拿铁少糖", None, "3"),
            ("拿铁，加糖", None, "standard"),
            ("拿铁多糖", None, "full"),
            ("拿铁，七分糖", "standard", "7"),
            ("", "standard", "standard"),
            ("", "unknown_option", "none"),
        ]
        for order, llm_sweetness, expected in cases:
            with self.subTest(order=order, llm_sweetness=llm_sweetness):
                parsed = {"drink_id": "americano"}
                if llm_sweetness is not None:
                    parsed["sweetness"] = llm_sweetness
                recipe = resolve_recipe(order.replace("拿铁", "美式"), parsed, cfg.recipes, cfg.drinks)
                self.assertEqual(recipe["sweetness"], expected)
                self.assertEqual([s["id"] for s in recipe["plan_steps"]],
                                 ["accept_order", *tabletop_actions(syrup=expected != "none")])

    def test_dynamic_iced_large_sweet_latte_plan(self) -> None:
        rt = make_dynamic_runtime()
        summary = Orchestrator(rt).run_cup("大杯冰五分糖美式", "dynamic-americano-iced")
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

        for drink, sweetness in product(("美式",), ("", "标准糖")):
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
                    patch.object(workstation, "owner", return_value=None), \
                    patch.object(workstation, "_find_proc_pid", return_value=None), \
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

    @unittest.skipUnless(sys.platform.startswith("linux"), "工作站使用 Linux")
    def test_detect_wifi_ip_reads_wireless_interface_and_respects_env(self):
        from services import workstation

        with patch.dict("os.environ", {"COFFEE_WIFI_IP": "10.20.30.40"}):
            self.assertEqual(workstation.detect_wifi_ip(), "10.20.30.40")
        with patch.dict("os.environ", {"COFFEE_WIFI_IP": "none"}):
            self.assertEqual(workstation.detect_wifi_ip(), "")
        sample = "3: wlp0s20f3    inet 192.168.50.88/24 brd 192.168.50.255 scope global dynamic wlp0s20f3\n"
        with patch.dict("os.environ", {"COFFEE_WIFI_IP": ""}, clear=False), \
                patch.object(workstation.subprocess, "check_output", side_effect=[sample, "Lab-WiFi\n"]), \
                scratch_directory() as fake_net:
            (fake_net / "wlp0s20f3" / "wireless").mkdir(parents=True)
            (fake_net / "eno1").mkdir(parents=True)
            real_path = workstation.Path
            with patch.object(workstation, "Path", lambda p: fake_net if str(p) == "/sys/class/net" else real_path(p)):
                info = workstation.detect_wifi_info()
                self.assertEqual((info["ip"], info["cidr"], info["ssid"]), ("192.168.50.88", "192.168.50.88/24", "Lab-WiFi"))
        # 验证不同 SSH 来源下的同网/跨网提醒文案。
        info = {"ip": "172.16.16.216", "cidr": "172.16.16.216/23", "ssid": "BAAI"}
        with patch.dict("os.environ", {"SSH_CLIENT": "172.16.16.75 51234 22"}):
            self.assertIn("同一无线网段", workstation._wifi_network_hint(info))
        with patch.dict("os.environ", {"SSH_CLIENT": "10.88.1.9 51234 22"}):
            hint = workstation._wifi_network_hint(info)
            self.assertIn("不在同一网段", hint)
            self.assertIn("BAAI", hint)
        with patch.dict("os.environ", {"SSH_CLIENT": "192.168.0.4 51234 22"}):
            hint = workstation._wifi_network_hint(info)
            self.assertIn("BAAI", hint)
            self.assertIn("连同一个 Wi-Fi", hint)
        # 无线切网瞬态窗口内（owner("wifi") 为 None），idle_workstation_services 与 stop 仍能兜底找到旧 wifi 进程。
        with patch.object(workstation, "owner", return_value=None), \
                patch.object(workstation, "_find_proc_pid", return_value=4321):
            pids = workstation.idle_workstation_services()
            self.assertEqual(pids["wifi"], 4321)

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

        with patch.dict("os.environ", {"COFFEE_NAVIGATION_ENABLED": "false"}):
            self.assertFalse(Config.from_env().navigation_enabled)
        prod = Config.from_env()
        self.assertTrue(prod.navigation_enabled)
        self.assertEqual(prod.impl_for("nav"), "remote")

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
        rt.cfg.drinks["americano"]["steps"][-1]["station"] = "handoff"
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
            "热美式", "unlabeled-start"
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
            stations={**rt.cfg.stations, "coffee_table": {"name": "咖啡制作桌", "pose": [0.0, 0.0, 0.0]}},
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
            target=lambda: summaries.append(Orchestrator(rt).run_cup("热美式", "nav-stop")),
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

    def test_latte_three_step_stillness_gate_before_navigating_to_ice_machine(self) -> None:
        from starbucks_agent.state import VlaResult

        with scratch_directory() as folder:
            wp_file = folder / "waypoints.json"
            wp_file.write_text(json.dumps({
                "原点": {"x": 0.0, "y": 0.0, "yaw_rad": 0.0},
                "制冰机": {"x": 0.0, "y": -0.3, "yaw_rad": 0.0},
            }, ensure_ascii=False), encoding="utf-8")
            with patch.dict("os.environ", {"COFFEE_WAYPOINTS_FILE": str(wp_file)}):
                rt = make_dynamic_runtime(step_timeout_s=0.001)
        rt.cfg = replace(rt.cfg, request_impl_overrides={"vla": "remote"})

        def running_infer(req):
            rt.ports.vla.inner.requests.append(req)
            return VlaResult(ok=True, request_id=req.request_id, meta={"task_status": "running"})

        # prepare_cup: 1 次通过；navigate_to 静止确认：先通过 1 次、检测到移动打断清零、再连续 2 次静止通过！
        nav_verdicts = iter([True, False, True, True])
        events: list[tuple[str, str]] = []

        def verify(payload):
            step = payload["step"]
            if step == "prepare_cup":
                events.append(("verify", step))
                return {"completed": True}
            ok = next(nav_verdicts)
            events.append(("stillness", f"{step}:{ok}"))
            return {"completed": ok}

        orig_go_to = rt.ports.nav.inner.go_to
        from starbucks_agent.state import NavResult

        def track_go_to(goal):
            events.append(("go_to", f"{goal.step}:{goal.station}"))
            if goal.station == "制冰机":
                self.assertEqual(goal.metadata.get("name"), "制冰机")
                self.assertEqual(goal.metadata.get("pose"), [0.0, -0.3, 0.0])
            else:
                self.assertEqual(goal.station, "原点")
                self.assertEqual(goal.metadata.get("name"), "原点")
                self.assertEqual(goal.metadata.get("pose"), [0.0, 0.0, 0.0])
            return orig_go_to(goal)

        cur_station = {"name": "原点"}

        def track_loc(timeout_s=None):
            return NavResult(ok=True, station=cur_station["name"], pose=[0.0, 0.0, 0.0])

        def track_go_to_and_update(goal):
            res = track_go_to(goal)
            if res.ok:
                cur_station["name"] = res.station
            return res

        rt.ports.vla.inner.infer = running_infer
        rt.ports.llm.inner.verify_completion = verify
        rt.ports.nav.inner.current_location = track_loc
        rt.ports.nav.inner.go_to = track_go_to_and_update

        summary = Orchestrator(rt).run_cup("拿铁", "latte-nav-gate")
        self.assertTrue(summary["ok"], summary.get("abort_reason"))
        self.assertEqual([s["step"] for s in summary["steps"]], ["accept_order", "prepare_cup", "navigate_to", "navigate_to"])
        self.assertEqual([r.step for r in rt.ports.vla.inner.requests], ["prepare_cup"])
        self.assertEqual(summary["steps"][2]["station"], "制冰机")
        self.assertEqual(summary["steps"][2]["completion_polls"], 4)
        self.assertEqual(summary["steps"][3]["station"], "原点")
        self.assertEqual(summary["steps"][3]["completion_polls"], 0)
        self.assertIn("nav_pre_wait:3s", [t["reason"] for t in summary["transitions"]])
        self.assertEqual(events, [
            ("verify", "prepare_cup"),
            ("stillness", "navigate_to:True"),
            ("stillness", "navigate_to:False"),
            ("stillness", "navigate_to:True"),
            ("stillness", "navigate_to:True"),
            ("go_to", "navigate_to:制冰机"),
            ("go_to", "navigate_to:原点"),
        ])

    def test_manual_stop_during_stillness_check_never_moves_chassis(self) -> None:
        from starbucks_agent.state import NavResult, VlaResult

        rt = make_dynamic_runtime(step_timeout_s=0.001)
        rt.cfg = replace(rt.cfg, request_impl_overrides={"vla": "remote"})
        rt.ports.nav.inner.current_location = lambda timeout_s=None: NavResult(ok=True, station="原点", pose=[0.0, 0.0, 0.0])
        rt.ports.vla.inner.infer = lambda req: VlaResult(ok=True, request_id=req.request_id, meta={"task_status": "running"})

        def stop_on_stillness(payload):
            if payload["step"] == "navigate_to":
                rt.stop_event.set()
                return {"completed": False}
            return {"completed": True}

        rt.ports.llm.inner.verify_completion = stop_on_stillness
        rt.ports.nav.inner.go_to = Mock(side_effect=AssertionError("must not navigate after manual stop"))
        summary = Orchestrator(rt).run_cup("拿铁", "stillness-stop")
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["abort_reason"], "manual_stop")
        rt.ports.nav.inner.go_to.assert_not_called()

    def test_check_teleop_accepts_ready_navigation_service(self) -> None:
        cfg = replace(
            Config(), impl="remote", navigation_enabled=True, camera_views=("head",),
            llm_api_key="test", drinks={"latte": {}},
        )
        stamps = [1, 2]

        def fake_get(url, timeout):
            if url.endswith("/status") and "8002" in url:
                body = {"state": "ready"}
            elif url.endswith("/status"):
                body = {"state": "idle"}
            else:
                body = {"observation": {"images": {"head": "data:image/jpeg;base64,/9j/2Q=="},
                                        "timestamp_ms": stamps.pop(0)}}
            return io.BytesIO(json.dumps(body).encode())

        with patch("starbucks_agent.clients.open_robot_url", side_effect=fake_get), patch("time.sleep"), \
                redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            self.assertTrue(check_teleop(cfg))

    def test_estop_cancel_survives_broken_config_and_go_to_503_cancels(self) -> None:
        cancels: list[str] = []

        class FakeNav:
            def cancel(self, request_id="", cancel_token=""):
                cancels.append(request_id)
                return True

        def make_handler(path: str, body: bytes = b"{}"):
            h = Handler.__new__(Handler)
            h.path = path
            h.headers = {"Content-Length": str(len(body))}
            h.rfile = io.BytesIO(body)
            h._json = Mock()
            return h

        with patch.object(Handler, "config", side_effect=ValueError("broken yaml")), \
                patch("starbucks_agent.clients.NavRemote", return_value=FakeNav()):
            h_cancel = make_handler("/api/nav/cancel", b'{"request_id":"r-1"}')
            h_cancel.do_POST()
            code, payload = h_cancel._json.call_args.args
            self.assertEqual(code, 200)
            self.assertTrue(payload["ok"])
            self.assertEqual(cancels, ["r-1"])

        cancels.clear()
        with patch.object(Handler, "_nav_proxy", return_value=(503, {"ok": False, "error": "timeout"})), \
                patch("starbucks_agent.clients.NavRemote", return_value=FakeNav()):
            h_goto = make_handler("/api/nav/go_to", b'{"station":"A"}')
            h_goto.do_POST()
            code, _ = h_goto._json.call_args.args
            self.assertEqual(code, 503)
            self.assertEqual(len(cancels), 1)
            self.assertTrue(cancels[0].startswith("webnav-"))

    def test_manual_stop_interrupts_hanging_verify_completion_immediately(self) -> None:
        from starbucks_agent.state import VlaResult

        rt = make_dynamic_runtime(step_timeout_s=0.001)
        rt.cfg = replace(rt.cfg, request_impl_overrides={"vla": "remote"}, llm_timeout_s=10.0)
        rt.ports.vla.inner.infer = lambda req: VlaResult(ok=True, request_id=req.request_id, meta={"task_status": "running"})
        entered = threading.Event()
        release = threading.Event()

        def hanging_verify(_payload):
            entered.set()
            release.wait(5.0)
            return {"completed": False}

        rt.ports.llm.inner.verify_completion = hanging_verify
        out: list[dict] = []
        worker = threading.Thread(target=lambda: out.append(Orchestrator(rt).run_cup("拿铁", "hang-stop")), daemon=True)
        worker.start()
        try:
            self.assertTrue(entered.wait(1.5))
            t0 = time.monotonic()
            rt.stop_event.set()
            worker.join(timeout=1.5)
            elapsed = time.monotonic() - t0
        finally:
            release.set()
        self.assertFalse(worker.is_alive())
        self.assertLess(elapsed, 1.0)
        self.assertEqual(out[0]["abort_reason"], "manual_stop")

    def test_safety_failure_cases_cancel_flag_and_disabled_nav_skips_stillness(self) -> None:
        from starbucks_agent.clients import NavRemote, VlaRemote
        from starbucks_agent.state import Ctx, NavGoal, NavResult, VlaRequest

        self.assertEqual(
            Orchestrator._nav_failure_case(NavResult(ok=False, error="chassis_topic_conflict:vr")),
            "chassis_topic_conflict",
        )
        self.assertEqual(
            Orchestrator._nav_failure_case(NavResult(ok=False, error="tracking_error_exceeded:pos=0.2m")),
            "tracking_error_exceeded",
        )
        self.assertEqual(
            Orchestrator._nav_failure_case(NavResult(ok=False, error="cancelled")),
            "cancelled",
        )

        # _cancel_active clears active_request_id BEFORE calling cancel()
        rt = make_dynamic_runtime(step_timeout_s=0.001)
        orch = Orchestrator(rt)
        ctx = Ctx(cup_id="c1", active_request_id="req-9", active_port="nav")
        seen_during_cancel: list[str] = []

        def check_cleared(_rid):
            seen_during_cancel.append(ctx.active_request_id)
            return False

        rt.ports.nav.inner.cancel = check_cleared
        self.assertFalse(orch._cancel_active(ctx))
        self.assertEqual(seen_during_cancel, [""])

        # navigation_enabled=False fails navigate_to immediately without calling verify_completion
        rt2 = make_dynamic_runtime(step_timeout_s=0.001)
        rt2.cfg = replace(rt2.cfg, navigation_enabled=False, request_impl_overrides={"vla": "remote"})
        calls: list[str] = []

        def track_verify(payload):
            calls.append(payload["step"])
            return {"completed": True}

        rt2.ports.llm.inner.verify_completion = track_verify
        summary = Orchestrator(rt2).run_cup("拿铁", "nav-off-skip-stillness")
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["abort_reason"], "navigation_disabled:navigate_to")
        self.assertNotIn("navigate_to", calls)

        # NavRemote records real cancelled=False when cancel fails; VlaRemote skips cancel on 409
        nav = NavRemote("http://unused:8002", 2.0)
        nav.http = Mock()
        nav.http.timeout_s = 2.0
        nav.http.post.side_effect = [TimeoutError("timed out"), OSError("down")]
        res = nav.go_to(NavGoal(step="brew", station="A", timeout_s=1.0, request_id="r-fail"))
        self.assertFalse(res.ok)
        self.assertFalse(res.meta["cancelled"])

        vla = VlaRemote("http://unused:8001", 2.0)
        vla.http = Mock()
        vla.http.timeout_s = 2.0
        vla.http.post.side_effect = urllib.error.HTTPError(
            "http://unused:8001/infer", 409, "Conflict", {}, io.BytesIO(b'{"error":"vla_busy"}')
        )
        vla_res = vla.infer(VlaRequest(step="brew", instruction="test", request_id="v-busy"))
        self.assertFalse(vla_res.ok)
        self.assertEqual(vla_res.error, "vla_busy")
        self.assertEqual(vla.http.post.call_count, 1)  # no /cancel after 409

        # Config rejects bool/negative & Memory survives corrupt file entries
        with self.assertRaises(ValueError):
            Config(timeout_s=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Config(degrade_retries=-1)
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "memory.json"
            mp.write_text('{"brew": {"pass": 2, "fail": "bad"}, "bad": 123}', encoding="utf-8")
            mem = Memory(mp)
            self.assertEqual(mem.stats("brew")["pass"], 2)
            self.assertEqual(mem.stats("brew")["fail"], 0)
            self.assertNotIn("bad", mem.data)

    def test_v092_safety_gates_multiview_timestamps_and_nonretriable_aborts(self) -> None:
        from starbucks_agent.app import Handler, OrderScheduler
        from starbucks_agent.clients import CameraRemote, NavRemote
        from starbucks_agent.plan import SKILLS, _vla_step
        from starbucks_agent.state import Ctx, NavGoal, NavResult, RobotStatus, VlaResult

        # 1. _navigate() must NOT send /cancel on chassis_topic_conflict, tracking_error_exceeded,
        #    or pre-motion HTTP 400 — otherwise 8002 injects a stop burst over an active publisher.
        for nav_res in (
            NavResult(ok=False, request_id="r-conf", error="chassis_topic_conflict:vr_teleop"),
            NavResult(ok=False, request_id="r-trk", error="tracking_error_exceeded:pos=0.20m"),
            NavResult(ok=False, request_id="r-400", error="unknown station: 制冰机", meta={"http_status": 400}),
        ):
            rt = make_dynamic_runtime(step_timeout_s=0.001)
            cancel_calls: list[str] = []
            rt.ports.nav.inner.status = lambda timeout_s=None: RobotStatus(state="ready")
            rt.ports.nav.inner.go_to = lambda goal, r=nav_res: replace(r, request_id=goal.request_id)
            rt.ports.nav.inner.cancel = lambda rid: (cancel_calls.append(rid) or True)
            orch = Orchestrator(rt)
            ctx = Ctx(cup_id="c-safe")
            skill = replace(SKILLS["navigate_to"], station="制冰机")
            out = orch._navigate(skill, ctx, 1.0)
            self.assertFalse(out.ok)
            self.assertEqual(cancel_calls, [], f"must not cancel after {nav_res.error}")

        # 2. NavRemote HTTP 500 with JSON body MUST still trigger /cancel and record http_status=500
        nav = NavRemote("http://unused:8002", 2.0)
        nav.http = Mock()
        nav.http.timeout_s = 2.0
        nav.http.post.side_effect = [
            urllib.error.HTTPError(
                "http://unused:8002/go_to", 500, "Server Error", {}, io.BytesIO(b'{"error":"bridge crash"}')
            ),
            {"ok": True},
        ]
        res500 = nav.go_to(NavGoal(step="navigate_to", station="制冰机", timeout_s=1.0, request_id="r-500"))
        self.assertFalse(res500.ok)
        self.assertEqual(res500.meta.get("http_status"), 500)
        self.assertTrue(res500.meta.get("cancelled"))
        self.assertEqual(nav.http.post.call_count, 2)

        # 3. CameraRemote uses head timestamp authority and drops stale auxiliary views (>2000ms lag)
        cam = CameraRemote("http://unused:8003", 2.0, views=("head", "torso"))
        cam.http = Mock()
        cam.http.get.return_value = {
            "ok": True,
            "observation": {
                "images": {"head": "data:image/jpeg;base64,AA==", "torso": "data:image/jpeg;base64,BB=="},
                "timestamp_ms": 99999,
            },
            "meta": {"timestamps_ms": {"head": 50000, "torso": 45000}},
        }
        obs = cam.frame("navigate_to")
        self.assertEqual(obs.timestamp_ms, 50000)
        self.assertEqual(list(obs.images.keys()), ["head"])

        # 4. OrderScheduler skips retries for non-retriable safety aborts even with recovery enabled
        rt_sched = make_dynamic_runtime(step_timeout_s=0.001)
        rt_sched.cfg = replace(rt_sched.cfg, recovery_enabled=True, order_retries=2)
        orch_sched = Orchestrator(rt_sched)
        run_calls = 0

        def fake_run_cup(order: str, cup_id: str):
            nonlocal run_calls
            run_calls += 1
            return {"ok": False, "order": order, "cup": cup_id,
                    "abort_reason": "nav_failed:制冰机:chassis_topic_conflict:vr_teleop"}

        orch_sched.run_cup = fake_run_cup  # type: ignore[method-assign]
        sched = OrderScheduler(orch_sched, rt_sched.cfg)
        sched.submit("拿铁", "cup-conflict")
        sched.run_pending()
        self.assertEqual(run_calls, 1)
        self.assertEqual(sched.jobs["cup-conflict"].status, "failed")
        self.assertTrue(sched.paused)

        # 5. /api/nav/status reuses pose from GET /status without calling GET /location
        h = Handler.__new__(Handler)
        h.path = "/api/nav/status"
        h.headers = {}
        h._json = Mock()
        fake_st = RobotStatus(state="ready", location="原点", meta={"pose": [0.1, 0.2, 0.3], "dry_run": True})
        with patch.object(Handler, "_nav_endpoint", return_value=("http://127.0.0.1:8002", 2.0)), \
             patch.object(NavRemote, "status", return_value=fake_st), \
             patch.object(NavRemote, "current_location", side_effect=AssertionError("redundant /location")):
            h.do_GET()
        code, body = h._json.call_args.args
        self.assertEqual(code, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["pose"], [0.1, 0.2, 0.3])

        # 6. _vla_step cancels 8001 if stop_event fires while infer() is in flight
        rt_vla = make_dynamic_runtime(step_timeout_s=0.001)
        vla_cancels: list[str] = []

        def infer_then_stop(req):
            rt_vla.stop_event.set()
            return VlaResult(ok=True, request_id=req.request_id)

        rt_vla.ports.vla.inner.infer = infer_then_stop
        rt_vla.ports.vla.inner.cancel = lambda rid: (vla_cancels.append(rid) or True)
        vla_ctx = Ctx(cup_id="v-stop")
        step_out = _vla_step(vla_ctx, rt_vla, "prepare_cup", "取杯")
        self.assertFalse(step_out.ok)
        self.assertEqual(step_out.error, "manual_stop")
        self.assertEqual(len(vla_cancels), 1)


class TestOrderQueue(unittest.TestCase):
    def test_sqlite_persistence_eta_reorder_and_restart_recovery(self) -> None:
        from starbucks_agent.order_store import SQLiteOrderStore

        with scratch_directory() as folder:
            db_path = folder / "orders.db"
            store = SQLiteOrderStore(db_path)
            try:
                created = store.enqueue_many(
                    [{"order": f"中杯热拿铁-{i}", "drink_id": "latte", "est_duration_s": 120} for i in range(1, 6)],
                    device_id="phone-A",
                    source="admin",
                )
                self.assertEqual([c["seq_no"] for c in created], [1, 2, 3, 4, 5])
                ids = [c["order_id"] for c in created]

                # 第 1 单制作中，其余 4 单预计开始时间为 2 / 4 / 6 / 8 分钟。
                store.mark_making(ids[0])
                snap = store.snapshot()
                self.assertEqual(snap["total_active"], 5)
                self.assertEqual(snap["total_est_min"], 10)
                self.assertEqual(snap["active"]["order_id"], ids[0])
                self.assertEqual(
                    [(p["seq_no"], p["eta_start_min"]) for p in snap["pending"]],
                    [(2, 2), (3, 4), (4, 6), (5, 8)],
                )

                # 鼠标拖拽：将 #5 拖到 #2 前面，预计时间实时更新。
                snap2 = store.reorder_pending([ids[4], ids[1], ids[2], ids[3]])
                self.assertEqual(
                    [(p["seq_no"], p["eta_start_min"]) for p in snap2["pending"]],
                    [(5, 2), (2, 4), (3, 6), (4, 8)],
                )

                # #1 完成后，#5 进入制作中，#2/#3/#4 立即递减为 2 / 4 / 6 分钟。
                store.mark_finished(ids[0], ok=True, summary={"ok": True, "steps": []})
                store.mark_making(ids[4])
                snap3 = store.snapshot()
                self.assertEqual(snap3["active"]["seq_no"], 5)
                self.assertEqual(
                    [(p["seq_no"], p["eta_start_min"]) for p in snap3["pending"]],
                    [(2, 2), (3, 4), (4, 6)],
                )
                dev = store.list_by_device("phone-A")
                self.assertEqual(dev["total_active"], 4)
                self.assertEqual(len(dev["orders"]), 5)
            finally:
                store.close()

            # 模拟服务重启：原 DB 重开并执行重启自检。
            reopened = SQLiteOrderStore(db_path)
            try:
                recovered = reopened.recover_after_restart()
                self.assertTrue(recovered["paused"])
                self.assertEqual(recovered["pause_reason"], "service_restarted_interrupted")
                self.assertEqual(recovered["recovered_interrupted"], [ids[4]])
                self.assertIsNone(recovered["active"])
                self.assertEqual(recovered["paused_order"]["order_id"], ids[4])
                self.assertEqual(recovered["paused_order"]["status"], "paused")
                self.assertEqual(recovered["paused_order"]["abort_reason"], "service_restarted")
                self.assertEqual([p["seq_no"] for p in recovered["pending"]], [2, 3, 4])
                self.assertEqual(recovered["total_active"], 4)
                hist_by_seq = {h["seq_no"]: h for h in recovered["history"]}
                self.assertEqual(hist_by_seq[1]["status"], "completed")
                self.assertNotIn(5, hist_by_seq)  # 重启中断单留在队列首位（paused），不提前移入历史
            finally:
                reopened.close()

    def test_partial_cancel_clear_all_requeue_and_history_cleanup(self) -> None:
        from starbucks_agent.order_store import SQLiteOrderStore

        with scratch_directory() as folder:
            store = SQLiteOrderStore(folder / "orders.db")
            try:
                created = store.enqueue_many(
                    [{"order": f"中杯热美式-{i}", "drink_id": "americano"} for i in range(1, 5)]
                )
                ids = [c["order_id"] for c in created]
                store.mark_making(ids[0])

                # 勾选部分取消 #2 和 #3，不影响制作中的 #1 和剩余待制作的 #4。
                cancelled, snap = store.cancel_pending([ids[1], ids[2]])
                self.assertEqual(cancelled, 2)
                self.assertEqual(snap["active"]["order_id"], ids[0])
                self.assertEqual([p["order_id"] for p in snap["pending"]], [ids[3]])
                self.assertEqual(snap["pending"][0]["eta_start_min"], 2)

                # 一键清空待制作，依然不影响制作中的 #1。
                cleared, snap2 = store.cancel_pending(clear_all=True)
                self.assertEqual(cleared, 1)
                self.assertEqual(snap2["pending"], [])
                self.assertEqual(snap2["active"]["order_id"], ids[0])

                # #1 失败后，支持一键补单置顶。
                store.mark_finished(
                    ids[0], ok=False, abort_reason="nav_failed:制冰机:timeout",
                    failed_step="navigate_to", failed_station="制冰机",
                )
                extra = store.enqueue_many([{"order": "大杯热美式", "drink_id": "americano"}])[0]
                requeued, snap3 = store.requeue_order_to_top(ids[0])
                self.assertEqual(requeued["order"], "中杯热美式-1")
                self.assertEqual(requeued["source"], "requeue")
                self.assertEqual(
                    [p["order_id"] for p in snap3["pending"]],
                    [requeued["order_id"], extra["order_id"]],
                )

                # 按状态清理历史记录（仅清 failed），保留 cancelled 记录，且不动 pending。
                deleted_fail, snap4 = store.clear_history(status_filter="failed")
                self.assertEqual(deleted_fail, 1)
                self.assertEqual(len(snap4["pending"]), 2)
                self.assertTrue(all(h["status"] == "cancelled" for h in snap4["history"]))

                # 勾选单条删除 + 一键清空剩余历史（尚有 pending，不重置单号）。
                del_one, _ = store.clear_history([ids[1]])
                self.assertEqual(del_one, 1)
                del_rest, snap5 = store.clear_history(clear_all=True)
                self.assertEqual(del_rest, 2)
                self.assertEqual(snap5["history"], [])
                self.assertEqual(len(snap5["pending"]), 2)
                keep_seq = store.enqueue_many([{"order": "中杯热美式-续号", "drink_id": "americano"}])[0]
                self.assertGreater(keep_seq["seq_no"], 6)

                # 清空全部排队单并模拟暂停后，在完全空闲态点「清空全部历史」→ 单号自动归零从 #1 开始并解除空暂停。
                store.cancel_pending(clear_all=True)
                store.set_paused(True, reason="order_failed")
                del_idle, snap6 = store.clear_history(clear_all=True)
                self.assertEqual(del_idle, 3)
                self.assertFalse(snap6["paused"])
                self.assertEqual(snap6["history"], [])
                fresh_first = store.enqueue_many([{"order": "中杯热美式-新第一单", "drink_id": "americano"}])[0]
                self.assertEqual(fresh_first["seq_no"], 1)
                self.assertEqual(fresh_first["display_no"], "#1")
            finally:
                store.close()

    def test_http_queue_serial_failure_pause_agent_resume_and_return_to_origin(self) -> None:
        from starbucks_agent import clients
        from starbucks_agent.queue_manager import OrderQueueManager
        from starbucks_agent.state import NavResult, RobotStatus, VlaResult

        with scratch_directory() as folder:
            db_path = folder / "orders.db"
            wp_file = folder / "waypoints.json"
            wp_file.write_text(json.dumps({
                "原点": {"x": 0.0, "y": 0.0, "yaw_rad": 0.0},
                "制冰机": {"x": 0.0, "y": -0.3, "yaw_rad": 0.0},
            }, ensure_ascii=False), encoding="utf-8")

            with patch.dict("os.environ", {"COFFEE_WAYPOINTS_FILE": str(wp_file)}):
                base_cfg = Config.from_env()
            fast_drinks = deepcopy(base_cfg.drinks)
            for drink in fast_drinks.values():
                for step in drink.get("steps", []):
                    step["timeout_s"] = 0.001
                    step["stillness_interval_s"] = 0.0
                    if "pre_wait_s" in step:
                        step["pre_wait_s"] = 0.0
            cfg = replace(
                base_cfg,
                impl="mock",
                navigation_enabled=True,
                mock_latency_ms=1.0,
                step_timeout_s=0.001,
                nav_timeout_s=5.0,
                recovery_enabled=False,
                drinks=fast_drinks,
                request_impl_overrides={"vla": "remote"},
            )

            first_entered = threading.Event()
            release_first = threading.Event()
            robot_state = {"station": "原点", "pose": [0.0, 0.0, 0.0]}
            nav_moves: list[tuple[str, str]] = []
            run_counter = {"n": 0}

            orig_build_ports = clients.build_ports

            def build_mock_ports(_cfg, faults=None):
                ports = orig_build_ports(replace(_cfg, impl="mock", request_impl_overrides={}), faults=faults)
                ports.plant.station = robot_state["station"]
                ports.plant.pose = list(robot_state["pose"])
                run_counter["n"] += 1
                this_run = run_counter["n"]

                def fake_infer(req):
                    return VlaResult(ok=True, request_id=req.request_id, meta={"task_status": "running"})

                def fake_verify(payload):
                    if this_run == 1 and payload["step"] == "prepare_cup":
                        first_entered.set()
                        release_first.wait(3.0)
                    return {"completed": True}

                def fake_location(timeout_s=None):
                    return NavResult(ok=True, station=robot_state["station"], pose=list(robot_state["pose"]))

                def fake_go_to(goal):
                    nav_moves.append((goal.step, goal.station))
                    # 第 1 单到达制冰机后在返回原点前人为制造一次失败，让机器人停在制冰机。
                    if this_run == 1 and goal.step == "navigate_to" and goal.station == "原点":
                        return NavResult(
                            ok=False, request_id=goal.request_id, station="",
                            pose=list(robot_state["pose"]), error="simulated_return_fail",
                        )
                    target_pose = list(_cfg.stations.get(goal.station, {}).get("pose") or [0.0, 0.0, 0.0])
                    robot_state["station"] = goal.station
                    robot_state["pose"] = target_pose
                    ports.plant.station = goal.station
                    ports.plant.pose = list(target_pose)
                    return NavResult(ok=True, request_id=goal.request_id, station=goal.station, pose=list(target_pose))

                ports.vla.inner.infer = fake_infer
                ports.vla.inner.cancel = lambda _rid, _tok="": True
                ports.llm.inner.verify_completion = fake_verify
                ports.nav.inner.status = lambda timeout_s=None: RobotStatus(
                    state="ready", location=robot_state["station"], meta={"pose": list(robot_state["pose"])}
                )
                ports.nav.inner.current_location = fake_location
                ports.nav.inner.go_to = fake_go_to
                return ports

            class TestQueueHandler(Handler):
                run_lock = threading.Lock()
                control_lock = threading.Lock()
                active_stop_event = None
                run_id = None
                progress = None
                result = None
                queue_manager = None
                orders_db_path = db_path

                @classmethod
                def config(cls):
                    return cfg

                def log_message(self, fmt, *args):
                    pass

            server = ThreadingHTTPServer(("127.0.0.1", 0), TestQueueHandler)
            srv_thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
            base_url = f"http://127.0.0.1:{server.server_port}"

            def req(path: str, *, method: str = "GET", body: dict | None = None):
                data = json.dumps(body, ensure_ascii=False).encode("utf-8") if method == "POST" else None
                request = urllib.request.Request(
                    base_url + path, data=data, headers={"Content-Type": "application/json"}, method=method
                )
                with local_http.open(request, timeout=5) as resp:
                    return resp.status, json.load(resp)

            def wait_until(pred, timeout: float = 5.0):
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    val = pred()
                    if val:
                        return val
                    time.sleep(0.03)
                raise AssertionError("condition timed out")

            try:
                with patch("starbucks_agent.app._run_config", return_value=cfg), \
                        patch("starbucks_agent.clients.build_ports", side_effect=build_mock_ports), \
                        patch.object(
                            OrderQueueManager,
                            "_query_live_robot_pose",
                            lambda _self, _c: {
                                "navigation_enabled": True,
                                "nav_online": True,
                                "nav_state": "ready",
                                "station": robot_state["station"],
                                "pose": list(robot_state["pose"]),
                                "origin_calibrated": True,
                                "error": "",
                            },
                        ):
                    TestQueueHandler.init_queue_manager(db_path=db_path)
                    srv_thread.start()

                    # 提交第 1 单（立即开做）并在其制作中继续加第 2 单（不再报 409）。
                    code1, res1 = req("/api/queue/enqueue", method="POST", body={"order": "中杯热拿铁", "cups": 1})
                    self.assertEqual(code1, 202)
                    first_id = res1["created"][0]["order_id"]
                    self.assertTrue(first_entered.wait(2.5))

                    # 制作期间手动微调底盘仍被 run_lock 互斥（409），但可正常加第 2 单入队。
                    with self.assertRaises(urllib.error.HTTPError) as nav_err:
                        req("/api/nav/move_relative", method="POST", body={"forward_m": 0.1})
                    self.assertEqual(nav_err.exception.code, 409)

                    code2, res2 = req("/api/queue/enqueue", method="POST", body={"order": "大杯热拿铁", "cups": 1})
                    self.assertEqual(code2, 202)
                    second_id = res2["created"][0]["order_id"]
                    self.assertEqual(res2["queue"]["total_active"], 2)
                    self.assertEqual(res2["queue"]["pending"][0]["eta_start_min"], 2)

                    # 放行第 1 单，触发其在制冰机返程失败 → 自动暂停队列，第 2 单不会自动启动。
                    release_first.set()

                    def _poll_paused():
                        snap = req("/api/status")[1]["queue"]
                        return snap if snap["paused"] and not snap["active"] else None

                    paused_snap = wait_until(_poll_paused)
                    self.assertEqual(robot_state["station"], "制冰机")
                    self.assertEqual(paused_snap["pending"][0]["order_id"], second_id)
                    self.assertEqual(paused_snap["paused_order"]["status"], "paused")
                    self.assertEqual(paused_snap["paused_order"]["order_id"], first_id)
                    self.assertEqual(paused_snap["history"], [])  # 异常暂停单留在队列首位，不提前移入历史

                    # 对失败单点「一键重做并置顶」→ 新单 #3 插到 #2 前面。
                    code_rq, res_rq = req("/api/queue/requeue", method="POST", body={"order_id": first_id})
                    self.assertEqual(code_rq, 200)
                    redo_id = res_rq["created"]["order_id"]
                    self.assertEqual([p["order_id"] for p in res_rq["queue"]["pending"]], [redo_id, second_id])

                    # 点击「继续制作」前调用 Agent 定位核查：准确检测到机器人在制冰机，距原点 0.30m，需先回原点。
                    code_prev, prev = req("/api/queue/resume_preview")
                    self.assertEqual(code_prev, 200)
                    self.assertTrue(prev["has_target"])
                    self.assertEqual(prev["target_order"]["order_id"], redo_id)
                    self.assertEqual(prev["robot"]["station"], "制冰机")
                    self.assertEqual(prev["first_station"], "原点")
                    self.assertTrue(prev["needs_return_nav"])
                    self.assertEqual(prev["distance_m"], 0.3)

                    # 确认恢复制作：Agent 必须先发 go_to(prepare_cup:原点) 回原点，再完整跑完 #3 和 #2。
                    nav_moves.clear()
                    code_res, _ = req("/api/queue/resume", method="POST", body={"order_id": redo_id})
                    self.assertEqual(code_res, 200)

                    def _poll_done():
                        snap = req("/api/status")[1]["queue"]
                        return snap if not snap["active"] and not snap["pending"] and not snap["paused"] else None

                    done_snap = wait_until(_poll_done, timeout=6.0)
                    self.assertEqual(done_snap["counts"]["completed"], 2)
                    self.assertEqual(done_snap["counts"]["failed"], 1)
                    self.assertEqual(nav_moves[0], ("prepare_cup", "原点"))
            finally:
                release_first.set()
                TestQueueHandler.shutdown_queue_manager()
                server.shutdown()
                server.server_close()
                if srv_thread.is_alive():
                    srv_thread.join(timeout=1)

    def test_stop_pauses_persistent_queue_without_blocking(self) -> None:
        with scratch_directory() as folder:
            db_path = folder / "orders.db"
            entered = threading.Event()
            cfg = replace(Config(), impl="mock", navigation_enabled=False, mock_latency_ms=1.0)

            def slow_runner(payload, *, stop_event, **kwargs):
                entered.set()
                stop_event.wait(3.0)
                return {
                    "ok": False,
                    "stopped": True,
                    "summaries": [{"ok": False, "order": payload["order"], "abort_reason": "manual_stop", "steps": []}],
                }

            class StopQueueHandler(Handler):
                run_lock = threading.Lock()
                control_lock = threading.Lock()
                active_stop_event = None
                run_id = None
                progress = None
                result = None
                queue_manager = None
                orders_db_path = db_path

                @classmethod
                def config(cls):
                    return cfg

                def log_message(self, fmt, *args):
                    pass

            server = ThreadingHTTPServer(("127.0.0.1", 0), StopQueueHandler)
            srv_thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
            base_url = f"http://127.0.0.1:{server.server_port}"

            def req(path: str, *, method: str = "GET", body: dict | None = None):
                data = json.dumps(body, ensure_ascii=False).encode("utf-8") if method == "POST" else None
                request = urllib.request.Request(
                    base_url + path, data=data, headers={"Content-Type": "application/json"}, method=method
                )
                with local_http.open(request, timeout=5) as resp:
                    return resp.status, json.load(resp)

            try:
                with patch("starbucks_agent.app.run_orders", side_effect=slow_runner):
                    StopQueueHandler.init_queue_manager(db_path=db_path)
                    srv_thread.start()

                    # 空闲无单时按空格急停（如底盘导航测试中），不应把空队列锁进暂停态。
                    idle_code, idle_body = req("/api/stop", method="POST", body={})
                    self.assertEqual(idle_code, 200)
                    self.assertFalse(idle_body["running"])
                    self.assertFalse(idle_body["paused"])
                    self.assertFalse(req("/api/queue")[1]["paused"])

                    # 随后正常下单仍应立刻自动启动制作。
                    code, _ = req("/api/queue/enqueue", method="POST", body={"order": "中杯热美式", "cups": 2})
                    self.assertEqual(code, 202)
                    self.assertTrue(entered.wait(2.0))

                    # 制作中调用 continue/retry 应被安全拒绝（HTTP 400）。
                    with self.assertRaises(urllib.error.HTTPError) as resume_busy:
                        req("/api/queue/resume", method="POST", body={"mode": "retry"})
                    self.assertEqual(resume_busy.exception.code, 400)

                    stop_code, stop_body = req("/api/stop", method="POST", body={})
                    self.assertEqual(stop_code, 200)
                    self.assertTrue(stop_body["paused"])

                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline:
                        snap = req("/api/status")[1]["queue"]
                        if not snap["active"] and snap["paused"]:
                            break
                        time.sleep(0.03)
                    self.assertTrue(snap["paused"])
                    self.assertEqual(len(snap["pending"]), 1)
                    self.assertEqual(snap["total_active"], 2)  # 暂停单 #1 留在队列首位 + #2 待制作
                    self.assertEqual(snap["paused_order"]["status"], "paused")
                    self.assertEqual(snap["paused_order"]["abort_reason"], "manual_stop")
                    self.assertEqual(snap["history"], [])  # 人工暂停不移入历史

                    # 清空排队单（含已暂停的 #1 与待制作 #2）后，自动解除空暂停并清空点单页残留结果。
                    req("/api/queue/cancel", method="POST", body={"clear_all": True})
                    after_cancel = req("/api/status")[1]
                    self.assertIsNone(after_cancel["run_id"])
                    self.assertIsNone(after_cancel["result"])
                    self.assertFalse(after_cancel["queue"]["paused"])
                    self.assertEqual(after_cancel["queue"]["counts"]["cancelled"], 2)
                    req("/api/queue/clear_history", method="POST", body={"clear_all": True})
                    cleared_status = req("/api/status")[1]
                    self.assertEqual(cleared_status["queue"]["history"], [])
            finally:
                StopQueueHandler.shutdown_queue_manager()
                server.shutdown()
                server.server_close()
                if srv_thread.is_alive():
                    srv_thread.join(timeout=1)

    def test_continue_from_breakpoint_and_inplace_retry_same_order_number(self) -> None:
        from starbucks_agent import clients
        from starbucks_agent.queue_manager import OrderQueueManager
        from starbucks_agent.state import NavResult, RobotStatus, VlaResult

        with scratch_directory() as folder:
            db_path = folder / "orders.db"
            wp_file = folder / "waypoints.json"
            wp_file.write_text(json.dumps({
                "原点": {"x": 0.0, "y": 0.0, "yaw_rad": 0.0},
                "制冰机": {"x": 0.0, "y": -0.3, "yaw_rad": 0.0},
            }, ensure_ascii=False), encoding="utf-8")

            with patch.dict("os.environ", {"COFFEE_WAYPOINTS_FILE": str(wp_file)}):
                base_cfg = Config.from_env()
            fast_drinks = deepcopy(base_cfg.drinks)
            for drink in fast_drinks.values():
                for step in drink.get("steps", []):
                    step["timeout_s"] = 0.001
                    step["stillness_interval_s"] = 0.0
                    if "pre_wait_s" in step:
                        step["pre_wait_s"] = 0.0
            cfg = replace(
                base_cfg,
                impl="mock",
                navigation_enabled=True,
                mock_latency_ms=1.0,
                step_timeout_s=0.001,
                nav_timeout_s=5.0,
                recovery_enabled=False,
                drinks=fast_drinks,
                request_impl_overrides={"vla": "remote"},
            )

            robot_state = {"station": "原点", "pose": [0.0, 0.0, 0.0]}
            vla_calls: list[str] = []
            nav_calls: list[tuple[str, str]] = []
            scenario = {"phase": "interrupt_on_nav"}
            orig_build_ports = clients.build_ports

            def build_mock_ports(_cfg, faults=None):
                ports = orig_build_ports(replace(_cfg, impl="mock", request_impl_overrides={}), faults=faults)

                def fake_infer(req):
                    vla_calls.append(req.step)
                    if scenario["phase"] == "fail_prepare_cup" and req.step == "prepare_cup":
                        return VlaResult(ok=False, request_id=req.request_id, error="vla_error")
                    return VlaResult(ok=True, request_id=req.request_id, meta={"task_status": "running"})

                def fake_verify(payload):
                    if scenario["phase"] == "interrupt_on_nav" and payload["step"] == "navigate_to":
                        # 模拟取杯贴标完成后，在导航静止检测阶段误触急停。
                        with ResumeModeHandler.control_lock:
                            if ResumeModeHandler.active_stop_event is not None:
                                ResumeModeHandler.active_stop_event.set()
                        return {"completed": False}
                    return {"completed": True}

                def fake_go_to(goal):
                    nav_calls.append((goal.step, goal.station))
                    target_pose = list(_cfg.stations.get(goal.station, {}).get("pose") or [0.0, 0.0, 0.0])
                    robot_state["station"] = goal.station
                    robot_state["pose"] = target_pose
                    return NavResult(ok=True, request_id=goal.request_id, station=goal.station, pose=list(target_pose))

                ports.vla.inner.infer = fake_infer
                ports.vla.inner.cancel = lambda _rid, _tok="": True
                ports.llm.inner.verify_completion = fake_verify
                ports.nav.inner.status = lambda timeout_s=None: RobotStatus(
                    state="ready", location=robot_state["station"], meta={"pose": list(robot_state["pose"])}
                )
                ports.nav.inner.current_location = lambda timeout_s=None: NavResult(
                    ok=True, station=robot_state["station"], pose=list(robot_state["pose"])
                )
                ports.nav.inner.go_to = fake_go_to
                return ports

            class ResumeModeHandler(Handler):
                run_lock = threading.Lock()
                control_lock = threading.Lock()
                active_stop_event = None
                run_id = None
                progress = None
                result = None
                queue_manager = None
                orders_db_path = db_path

                @classmethod
                def config(cls):
                    return cfg

                def log_message(self, fmt, *args):
                    pass

            server = ThreadingHTTPServer(("127.0.0.1", 0), ResumeModeHandler)
            srv_thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
            base_url = f"http://127.0.0.1:{server.server_port}"

            def req(path: str, *, method: str = "GET", body: dict | None = None):
                data = json.dumps(body, ensure_ascii=False).encode("utf-8") if method == "POST" else None
                request = urllib.request.Request(
                    base_url + path, data=data, headers={"Content-Type": "application/json"}, method=method
                )
                with local_http.open(request, timeout=5) as resp:
                    return resp.status, json.load(resp)

            def wait_until(pred, timeout: float = 5.0):
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    val = pred()
                    if val:
                        return val
                    time.sleep(0.03)
                raise AssertionError("condition timed out")

            try:
                with patch("starbucks_agent.app._run_config", return_value=cfg), \
                        patch("starbucks_agent.clients.build_ports", side_effect=build_mock_ports), \
                        patch.object(
                            OrderQueueManager,
                            "_query_live_robot_pose",
                            lambda _self, _c: {
                                "navigation_enabled": True,
                                "nav_online": True,
                                "nav_state": "ready",
                                "station": robot_state["station"],
                                "pose": list(robot_state["pose"]),
                                "origin_calibrated": True,
                                "error": "",
                            },
                        ):
                    ResumeModeHandler.init_queue_manager(db_path=db_path)
                    srv_thread.start()

                    # 场景 1：#1 完成取杯贴标后，在第 3 步误触急停 → 默认推荐「继续本单（从第 3 步续作）」。
                    _, enq1 = req("/api/queue/enqueue", method="POST", body={"order": "中杯热拿铁", "cups": 1})
                    ord1_id = enq1["created"][0]["order_id"]

                    def _wait_ord1_paused():
                        s = req("/api/status")[1]["queue"]
                        return s if s["paused"] and not s["active"] and s["paused_order"] else None

                    ord1_paused = wait_until(_wait_ord1_paused)
                    self.assertEqual(ord1_paused["paused_order"]["order_id"], ord1_id)
                    self.assertEqual(ord1_paused["history"], [])  # 误触暂停留在队列首位，不进历史
                    failed_status_1 = req("/api/status")[1]
                    failed_run_id_1 = failed_status_1["run_id"]
                    self.assertTrue(str(failed_run_id_1).startswith(ord1_id + ":"))
                    self.assertEqual(vla_calls, ["prepare_cup"])
                    self.assertEqual(nav_calls, [])

                    _, prev1 = req("/api/queue/resume_preview")
                    self.assertEqual(prev1["mode"], "continue")
                    self.assertEqual(prev1["available_modes"], ["continue", "retry"])
                    self.assertEqual(prev1["start_step_index"], 2)
                    self.assertEqual(prev1["target_order"]["order_id"], ord1_id)
                    self.assertEqual([s["already_passed"] for s in prev1["plan_steps"]], [True, True, False, False])
                    self.assertEqual(prev1["first_station"], "制冰机")

                    # 执行「继续本单」：沿用原单号 #1，跳过 prepare_cup（不再发 VLA），直接跑第 3、4 步。
                    scenario["phase"] = "normal"
                    vla_calls.clear()
                    nav_calls.clear()
                    code_cont, _ = req("/api/queue/resume", method="POST", body={"mode": "continue", "order_id": ord1_id})
                    self.assertEqual(code_cont, 200)

                    def _wait_ord1_done():
                        s = req("/api/status")[1]["queue"]
                        return s if not s["active"] and not s["pending"] and not s["paused"] and s["counts"]["completed"] == 1 else None

                    done1 = wait_until(_wait_ord1_done)
                    # 原地续作每次执行分配全新 run_id，保证网页轮询带旧 known_result 时必能刷新到新结果。
                    after_cont_status = req(f"/api/status?known_result={failed_run_id_1}")[1]
                    self.assertNotEqual(after_cont_status["run_id"], failed_run_id_1)
                    self.assertTrue(after_cont_status["result"]["ok"])
                    self.assertEqual(vla_calls, [])  # 未重复执行 prepare_cup
                    self.assertEqual(nav_calls, [("navigate_to", "制冰机"), ("navigate_to", "原点")])
                    self.assertEqual(done1["history"][0]["order_id"], ord1_id)
                    self.assertEqual(done1["history"][0]["seq_no"], 1)
                    self.assertEqual(done1["history"][0]["summary"]["resumed_from_step"], 2)
                    self.assertEqual([s["verdict"] for s in done1["history"][0]["summary"]["steps"]], ["pass"] * 4)

                    # 场景 2：#2 在第 2 步（取杯贴标）直接失败 → 仅提供「重做本单」，沿用原单号 #2 重跑不新建重复单。
                    scenario["phase"] = "fail_prepare_cup"
                    _, enq2 = req("/api/queue/enqueue", method="POST", body={"order": "中杯热拿铁", "cups": 1})
                    ord2_id = enq2["created"][0]["order_id"]

                    def _wait_ord2_failed():
                        s = req("/api/status")[1]["queue"]
                        return s if s["paused"] and not s["active"] and s["paused_order"] else None

                    ord2_paused = wait_until(_wait_ord2_failed)
                    self.assertEqual(ord2_paused["paused_order"]["order_id"], ord2_id)
                    self.assertEqual(ord2_paused["counts"]["failed"], 0)  # 未提前移入历史
                    failed_run_id_2 = req("/api/status")[1]["run_id"]
                    _, prev2 = req("/api/queue/resume_preview")
                    self.assertEqual(prev2["mode"], "retry")
                    self.assertEqual(prev2["available_modes"], ["retry"])
                    self.assertFalse(prev2["failed_order"]["can_continue"])
                    self.assertEqual(prev2["target_order"]["order_id"], ord2_id)

                    # 人工点击弹窗里的指定步骤芯片（如机器人在制冰机，直接跳过前 3 步，从第 4 步「导航至原点」开始）也能精确预览并执行。
                    robot_state["station"] = "制冰机"
                    robot_state["pose"] = [0.0, -0.3, 0.0]
                    _, prev2_jump = req(
                        f"/api/queue/resume_preview?order_id={ord2_id}&mode=continue&start_step_index=3"
                    )
                    self.assertEqual(prev2_jump["mode"], "continue")
                    self.assertEqual(prev2_jump["start_step_index"], 3)
                    self.assertEqual(prev2_jump["first_station"], "原点")
                    self.assertTrue(prev2_jump["needs_return_nav"])
                    self.assertEqual([s["already_passed"] for s in prev2_jump["plan_steps"]], [True, True, True, False])

                    scenario["phase"] = "normal"
                    vla_calls.clear()
                    nav_calls.clear()
                    _, _ = req(
                        "/api/queue/resume",
                        method="POST",
                        body={"mode": "continue", "order_id": ord2_id, "start_step_index": 3},
                    )

                    def _wait_ord2_done():
                        s = req("/api/status")[1]["queue"]
                        return s if not s["active"] and not s["pending"] and not s["paused"] and s["counts"]["completed"] == 2 else None

                    done2 = wait_until(_wait_ord2_done)
                    after_retry_status = req(f"/api/status?known_result={failed_run_id_2}")[1]
                    self.assertNotEqual(after_retry_status["run_id"], failed_run_id_2)
                    self.assertTrue(after_retry_status["result"]["ok"])
                    self.assertEqual(vla_calls, [])  # 人工跳过 prepare_cup，未发 VLA
                    self.assertEqual(nav_calls, [("navigate_to", "原点")])
                    self.assertEqual(done2["counts"]["failed"], 0)  # 原地恢复，未残留失败单，也未创建 #3
                    self.assertEqual(len(done2["history"]), 2)
                    self.assertEqual(done2["history"][0]["order_id"], ord2_id)
                    self.assertEqual(done2["history"][0]["seq_no"], 2)
                    self.assertEqual(done2["history"][0]["summary"]["resumed_from_step"], 3)

                    # 场景 3：「再来一单」(to_top=False) 应追加到队尾而非插到第 1 位。
                    req("/api/queue/pause", method="POST", body={"reason": "manual_pause"})
                    _, enq3 = req("/api/queue/enqueue", method="POST", body={"order": "大杯热拿铁", "cups": 1})
                    ord3_id = enq3["created"][0]["order_id"]
                    _, again_res = req("/api/queue/requeue", method="POST", body={"order_id": ord1_id, "to_top": False})
                    again_id = again_res["created"]["order_id"]
                    self.assertEqual([p["order_id"] for p in again_res["queue"]["pending"]], [ord3_id, again_id])
                    self.assertEqual(again_res["created"]["source"], "admin")
            finally:
                ResumeModeHandler.shutdown_queue_manager()
                server.shutdown()
                server.server_close()
                if srv_thread.is_alive():
                    srv_thread.join(timeout=1)


class TestAnomalyChannelAndRecovery(unittest.TestCase):
    """通道 2 独立失败检测、防抖器、多厂商客户端与 recovery.yaml 急停暂停闭环测试。"""

    def test_failure_tracker_consecutive_debounce_frozen_frame_and_window_mode(self) -> None:
        from starbucks_agent.anomaly import FailureTracker, resolve_step_anomaly_cases

        recovery_cfg = {
            "object_dropped": {
                "description": "掉杯/翻倒",
                "detect_hint": "杯子掉地上或倒桌上",
                "confirm_mode": "consecutive",
                "confirm_polls": 3,
                "confirm_interval_s": 0.5,
                "min_elapsed_s": 0.0,
                "human_hint": "请复位杯子",
            },
            "grasp_failed": {
                "description": "抓空",
                "detect_hint": "反复抓空",
                "confirm_mode": "window",
                "window_hits": 3,
                "window_size": 4,
                "min_elapsed_s": 20.0,
            },
        }
        cases = resolve_step_anomaly_cases(
            {"failure_cases": ["object_dropped", "grasp_failed"]},
            recovery_cfg,
        )
        tracker = FailureTracker(cases)

        # 第 1 帧命中 -> 疑似 1/3
        d1 = tracker.observe("object_dropped", reason="疑似翻倒", timestamp_ms=1000, elapsed_s=5.0)
        self.assertTrue(d1.suspect)
        self.assertFalse(d1.confirmed)
        self.assertEqual((d1.streak, d1.required), (1, 3))

        # 冻结帧（同 timestamp_ms）绝不重复计次
        d_dup = tracker.observe("object_dropped", reason="同帧", timestamp_ms=1000, elapsed_s=5.2)
        self.assertEqual(d_dup.skipped_reason, "duplicate_frame")
        self.assertEqual(d_dup.streak, 1)

        # 接口异常不误加也不清零已有疑似状态
        d_err = tracker.observe("none", reason="timeout", timestamp_ms=1100, elapsed_s=5.5, is_error=True)
        self.assertEqual(d_err.skipped_reason, "detector_error")
        self.assertTrue(d_err.suspect)
        self.assertEqual(d_err.streak, 1)

        # 新帧恢复正常 -> 连续计数清零（过滤单帧误判）
        d_ok = tracker.observe("none", reason="杯子正立", timestamp_ms=1200, elapsed_s=6.0)
        self.assertFalse(d_ok.suspect)
        self.assertFalse(d_ok.confirmed)
        self.assertEqual(d_ok.streak, 0)

        # 连续 3 帧不同时间戳命中 -> 1/3 -> 2/3 -> 3/3 确认
        self.assertFalse(tracker.observe("object_dropped", reason="倒了", timestamp_ms=1300, elapsed_s=7.0).confirmed)
        self.assertFalse(tracker.observe("object_dropped", reason="倒了", timestamp_ms=1400, elapsed_s=7.5).confirmed)
        d_conf = tracker.observe("object_dropped", reason="确认倒桌", timestamp_ms=1500, elapsed_s=8.0)
        self.assertTrue(d_conf.confirmed)
        self.assertEqual((d_conf.case_id, d_conf.streak, d_conf.required), ("object_dropped", 3, 3))
        self.assertEqual(d_conf.human_hint, "请复位杯子")

        # 窗口模式 + 豁免期验证（前 20 秒不计入抓空，之后 4 帧命中 3 帧触发）
        tracker2 = FailureTracker({"grasp_failed": cases["grasp_failed"]})
        self.assertEqual(
            tracker2.observe("grasp_failed", timestamp_ms=100, elapsed_s=10.0).skipped_reason,
            "grace_period",
        )
        self.assertFalse(tracker2.observe("grasp_failed", timestamp_ms=200, elapsed_s=21.0).confirmed)
        self.assertFalse(tracker2.observe("none", timestamp_ms=300, elapsed_s=22.0).confirmed)
        self.assertFalse(tracker2.observe("grasp_failed", timestamp_ms=400, elapsed_s=23.0).confirmed)
        d_win = tracker2.observe("grasp_failed", timestamp_ms=500, elapsed_s=24.0)
        self.assertTrue(d_win.confirmed)
        self.assertEqual((d_win.streak, d_win.required), (3, 3))

    def test_anomaly_llm_remote_supports_gemini_and_whitelists_cases(self) -> None:
        from PIL import Image
        from starbucks_agent.clients import AnomalyLlmRemote

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (160, 110, 70)).save(buf, format="JPEG", quality=80)
        tiny = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        payload = {
            "step": "prepare_cup",
            "instruction": "取杯贴标",
            "elapsed_s": 12.3,
            "cases": {"object_dropped": "杯子掉落或翻倒"},
            "observation": {"images": {"head": tiny}},
            "history": [],
        }

        # Gemini 原生协议：覆盖 robotics-er / 3.8-flash（thinkingBudget=0）、3-flash（MINIMAL）、3.5-lite（无 thinkingConfig）与白名单校验
        for model_name, expected_tcfg in (
            ("gemini-robotics-er-2-preview", {"thinkingBudget": 0}),
            ("gemini-3.8-flash", {"thinkingBudget": 0}),
            ("gemini-3-flash-preview", {"thinkingLevel": "MINIMAL"}),
            ("gemini-3.5-flash-lite", None),
        ):
            gem = AnomalyLlmRemote(
                "https://generativelanguage.googleapis.com", 10.0,
                api_key="test-gem-key", model=model_name, provider="gemini",
            )
            try:
                self.assertEqual(gem.provider, "gemini")
                captured: list[tuple[str, dict]] = []

                def fake_gem_post(path, body, _cap=captured):
                    _cap.append((path, body))
                    return {
                        "candidates": [{
                            "content": {
                                "parts": [{"text": '{"anomaly":"object_dropped","reason":"杯子倒在桌上"}'}]
                            }
                        }]
                    }

                gem.http.post = fake_gem_post
                res = gem.detect_anomaly(payload)
                self.assertEqual(res, {"anomaly": "object_dropped", "reason": "杯子倒在桌上"})
                self.assertEqual(captured[0][0], f"/v1beta/models/{model_name}:generateContent")
                self.assertEqual(captured[0][1]["generationConfig"]["responseMimeType"], "application/json")
                self.assertEqual(captured[0][1]["generationConfig"].get("thinkingConfig"), expected_tcfg)
                self.assertEqual(captured[0][1]["contents"][0]["parts"][1]["inlineData"]["mimeType"], "image/jpeg")

                # 非白名单异常应被拦截并标记 error
                gem.http.post = lambda path, body: {
                    "candidates": [{
                        "content": {
                            "parts": [{"text": '{"anomaly":"invented_fault","reason":"臆造异常"}'}]
                        }
                    }]
                }
                res_bad = gem.detect_anomaly(payload)
                self.assertEqual(res_bad["anomaly"], "none")
                self.assertTrue(res_bad.get("error"))
            finally:
                gem.close()

    def test_channel2_confirmed_drop_stops_channel1_triggers_nav_estop_and_pauses_queue(self) -> None:
        from starbucks_agent.clients import _Counting

        rt = make_visual_runtime()
        recovery_cases = {
            "object_dropped": {
                "description": "杯子掉落或翻倒",
                "detect_hint": "杯子倒桌上或掉地上",
                "confirm_mode": "consecutive",
                "confirm_polls": 3,
                "confirm_interval_s": 0.001,
                "decision_mode": "rule",
                "estop_nav": True,
                "actions": ["manual", "abort"],
                "default_action": "manual",
                "max_retries": 0,
                "human_hint": "请清理并复位杯子",
            }
        }
        rt.cfg = replace(
            rt.cfg,
            navigation_enabled=True,
            recovery_enabled=True,
            recovery=recovery_cases,
            failure_detection_mode="active",
            anomaly_poll_interval_s=0.0,
            anomaly_watch_during_wait=False,
            default_failure_cases=("object_dropped",),
        )
        # 即使通道 1 在第 1~3 轮都返回 completed=True，通道 2 的安全互锁也应暂缓放行并在第 3 帧确认后急停！
        ch1_calls = []
        rt.ports.llm.inner.verify_completion = lambda p: (ch1_calls.append(p["poll_index"]), {"completed": True})[1]

        class FakeAnomalyLlm:
            def __init__(self) -> None:
                self.calls_seen: list[dict] = []

            def detect_anomaly(self, payload: dict) -> dict:
                self.calls_seen.append(payload)
                return {"anomaly": "object_dropped", "reason": "杯子横倒在桌面"}

        anom_inner = FakeAnomalyLlm()
        rt.ports.anomaly_llm = _Counting(anom_inner)
        nav_cancels: list[str] = []
        orig_nav_cancel = rt.ports.nav.inner.cancel
        rt.ports.nav.inner.cancel = lambda rid="", tok="": (nav_cancels.append(rid), orig_nav_cancel(rid, tok))[1]
        progress_snaps: list[dict] = []

        scheduler = OrderScheduler(Orchestrator(rt, on_progress=progress_snaps.append), rt.cfg)
        scheduler.submit("拿铁", "drop-cup-1")
        scheduler.submit("拿铁", "drop-cup-2")
        summaries = scheduler.run_pending()

        self.assertEqual(len(summaries), 1)
        summary = summaries[0]
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["abort_reason"], "manual_intervention_required:prepare_cup:object_dropped")
        self.assertTrue(scheduler.paused)
        self.assertEqual(scheduler.status("drop-cup-2")["status"], "queued")
        self.assertEqual(len(anom_inner.calls_seen), 3)
        self.assertEqual(len(ch1_calls), 3)  # 第 3 轮通道 2 确认后立刻停，绝不进入下一步
        self.assertEqual(len(nav_cancels), 1)  # 触发了底盘导航急停
        self.assertEqual(rt.ports.llm.inner.diagnoses, [])  # decision_mode=rule 不额外调用诊断模型
        self.assertEqual([r.step for r in rt.ports.vla.inner.requests], ["prepare_cup"])
        self.assertIn(rt.ports.vla.inner.requests[0].request_id, rt.ports.vla.inner._cancelled)
        step = summary["steps"][-1]
        self.assertEqual(step["verdict"], "fail")
        self.assertEqual(step["error"], "visual_anomaly:object_dropped")
        self.assertEqual(step["diagnosis"]["case_id"], "object_dropped")
        self.assertEqual(step["diagnosis"]["action"], "manual")
        self.assertEqual(step["diagnosis"]["human_hint"], "请清理并复位杯子")
        self.assertIn("recovery:object_dropped:manual", step["degraded"])
        self.assertEqual(summary["calls"]["anomaly_llm"], 3)
        self.assertTrue(any(p.get("anomaly_state") == "suspect" for p in progress_snaps))
        self.assertTrue(any(p.get("anomaly_state") == "confirmed" for p in progress_snaps))

    def test_channel2_detects_drop_during_prewait_before_channel1_starts(self) -> None:
        from starbucks_agent.clients import _Counting

        rt = make_visual_runtime()
        # 给较长预留时间，验证通道 2 在预留等待期内即可快判掉杯并急停，通道 1 一次都不会被调用。
        for st in rt.cfg.drinks["latte"]["steps"]:
            if st["id"] == "prepare_cup":
                st["timeout_s"] = 1.5
        rt.cfg = replace(
            rt.cfg,
            navigation_enabled=True,
            recovery_enabled=True,
            recovery={
                "object_dropped": {
                    "description": "掉杯",
                    "detect_hint": "掉杯",
                    "confirm_mode": "consecutive",
                    "confirm_polls": 2,
                    "confirm_interval_s": 0.01,
                    "decision_mode": "rule",
                    "estop_nav": True,
                    "actions": ["manual", "abort"],
                    "default_action": "manual",
                    "max_retries": 0,
                }
            },
            failure_detection_mode="active",
            history_sample_interval_s=0.05,
            anomaly_poll_interval_s=0.01,
            anomaly_watch_during_wait=True,
            default_failure_cases=("object_dropped",),
        )
        ch1_called = []
        rt.ports.llm.inner.verify_completion = lambda p: (ch1_called.append(p), {"completed": True})[1]

        class DropImmediately:
            def detect_anomaly(self, payload: dict) -> dict:
                return {"anomaly": "object_dropped", "reason": "杯子从桌面消失"}

        rt.ports.anomaly_llm = _Counting(DropImmediately())
        nav_cancels: list[str] = []
        rt.ports.nav.inner.cancel = lambda rid="", tok="": (nav_cancels.append(rid), True)[1]

        summary = Orchestrator(rt).run_cup("拿铁", "wait-drop")
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["abort_reason"], "manual_intervention_required:prepare_cup:object_dropped")
        self.assertEqual(ch1_called, [])  # 通道 1 根本没启动就已经完成急停
        self.assertEqual(len(nav_cancels), 1)
        self.assertEqual(summary["calls"]["anomaly_llm"], 2)

    def test_channel2_shadow_mode_logs_without_aborting_or_stopping_nav(self) -> None:
        from starbucks_agent.clients import _Counting

        rt = make_visual_runtime()
        rt.cfg = replace(
            rt.cfg,
            navigation_enabled=True,
            recovery_enabled=True,
            recovery={
                "object_dropped": {
                    "description": "掉杯",
                    "detect_hint": "掉杯",
                    "confirm_mode": "consecutive",
                    "confirm_polls": 2,
                    "confirm_interval_s": 0.001,
                    "decision_mode": "rule",
                    "estop_nav": True,
                    "actions": ["manual", "abort"],
                    "default_action": "manual",
                    "max_retries": 0,
                }
            },
            failure_detection_mode="shadow",
            anomaly_poll_interval_s=0.0,
            anomaly_watch_during_wait=False,
            default_failure_cases=("object_dropped",),
        )
        polls = [0]
        rt.ports.llm.inner.verify_completion = lambda p: (
            polls.__setitem__(0, polls[0] + 1),
            {"completed": polls[0] >= 2},
        )[1]

        class AlwaysDrop:
            def detect_anomaly(self, payload: dict) -> dict:
                return {"anomaly": "object_dropped", "reason": "影子测试"}

        rt.ports.anomaly_llm = _Counting(AlwaysDrop())
        nav_cancels: list[str] = []
        rt.ports.nav.inner.cancel = lambda rid="", tok="": (nav_cancels.append(rid), True)[1]
        snaps: list[dict] = []

        summary = Orchestrator(rt, on_progress=snaps.append).run_cup("拿铁", "shadow-cup")
        self.assertTrue(summary["ok"], summary["abort_reason"])
        self.assertEqual(nav_cancels, [])
        self.assertTrue(any(p.get("anomaly_state") == "shadow_confirmed" for p in snaps))

    def test_unified_object_dropped_estops_in_2_frames_and_supports_continue_retry_skip(self) -> None:
        from starbucks_agent.clients import _Counting
        from starbucks_agent.order_store import SQLiteOrderStore
        from starbucks_agent.queue_manager import OrderQueueManager

        cfg_real = Config.from_env()
        rt = make_visual_runtime()
        # 全部桌面步骤统一继承 default_failure_cases = (object_dropped,)（翻倒在桌或掉地上，2 帧即急停）
        rt.cfg = replace(
            rt.cfg,
            navigation_enabled=True,
            recovery_enabled=True,
            recovery=cfg_real.recovery,
            failure_detection_mode="active",
            anomaly_poll_interval_s=0.0,
            anomaly_watch_during_wait=False,
            default_failure_cases=("object_dropped",),
            drinks={
                "americano": {
                    "id": "americano",
                    "name": "美式",
                    "station": "coffee_table",
                    "options": {"size": ["medium"], "serving": ["hot"], "sweetness": ["none"]},
                    "defaults": {"size": "medium", "serving": "hot", "sweetness": "none"},
                    "steps": [
                        {"id": "accept_order"},
                        {"id": "prepare_cup", "timeout_s": 0.001,
                         "completion_check": "cup ok", "visual_history": True},
                        {"id": "add_milk", "timeout_s": 0.001,
                         "completion_check": "milk ok", "visual_history": True},
                    ],
                }
            },
        )
        seen_cases_by_step: dict[str, list[str]] = {}

        class FakeUnifiedAnomaly:
            def detect_anomaly(self, payload: dict) -> dict:
                step = payload["step"]
                seen_cases_by_step[step] = sorted(payload["cases"].keys())
                if step == "prepare_cup":
                    return {"anomaly": "none", "reason": "杯子正立正常"}
                return {"anomaly": "object_dropped", "reason": "饮用杯横向翻倒在桌面"}

        rt.ports.anomaly_llm = _Counting(FakeUnifiedAnomaly())
        rt.ports.llm.inner.verify_completion = lambda p: {"completed": p["step"] == "prepare_cup"}
        nav_cancels: list[str] = []
        rt.ports.nav.inner.cancel = lambda rid="", tok="": (nav_cancels.append(rid), True)[1]

        summary = Orchestrator(rt).run_cup("美式", "cup-unified-drop")
        self.assertFalse(summary["ok"])
        self.assertEqual(seen_cases_by_step["prepare_cup"], ["object_dropped"])
        self.assertEqual(seen_cases_by_step["add_milk"], ["object_dropped"])
        self.assertEqual(summary["abort_reason"], "manual_intervention_required:add_milk:object_dropped")
        self.assertEqual(len(nav_cancels), 1)
        self.assertEqual(summary["steps"][-1]["step"], "add_milk")
        self.assertEqual(summary["steps"][-1]["diagnosis"]["case_id"], "object_dropped")

        # 验证急停暂停后：默认从中断步 add_milk 继续（误判可直接 1 键续作），且无待做单也能跳过本单
        with scratch_directory() as folder:
            store = SQLiteOrderStore(folder / "orders.db")
            try:
                created = store.enqueue_many(
                    [{"order": "美式", "drink_id": "americano", "cups": 1, "est_duration_s": 120}],
                    source="admin",
                )
                oid = created[0]["order_id"]
                store.mark_making(oid)
                store.mark_paused(
                    oid,
                    summary=summary,
                    abort_reason=summary["abort_reason"],
                    failed_step="add_milk",
                    failed_station="coffee_table",
                )
                store.set_paused(True, reason=summary["abort_reason"])
                qm = OrderQueueManager(
                    store=store,
                    config_loader=lambda: replace(rt.cfg, navigation_enabled=False),
                    order_runner=lambda *a, **kw: {"ok": True, "summaries": []},
                    run_lock=threading.Lock(),
                    control_lock=threading.Lock(),
                    on_run_start=lambda *a: None,
                    on_progress=lambda *a: None,
                    on_run_finish=lambda *a: None,
                    auto_start=False,
                )
                prev = qm.resume_preview()
                self.assertEqual(prev["mode"], "continue")
                self.assertEqual(prev["start_step_index"], 2)
                self.assertTrue(prev["failed_order"]["can_skip"])
                self.assertIn("翻倒", prev["failed_order"]["failed_detail"])

                prev_skip = qm.resume_preview(order_id=oid, mode="skip")
                self.assertEqual(prev_skip["mode"], "skip")
                self.assertFalse(prev_skip["has_target"])

                after_skip = qm.resume(order_id=oid, mode="skip")
                self.assertFalse(after_skip["paused"])
                self.assertIsNone(after_skip["paused_order"])
                self.assertEqual(len(after_skip["history"]), 1)
                self.assertEqual(after_skip["history"][0]["status"], "failed")
            finally:
                qm.shutdown()

    def test_channel2_freezes_past_evidence_during_suspect_recheck_and_unfreezes_on_recovery(self) -> None:
        from starbucks_agent.clients import _Counting

        rt = make_visual_runtime()
        rt.cfg = replace(
            rt.cfg,
            navigation_enabled=True,
            recovery_enabled=True,
            recovery={
                "object_dropped": {
                    "description": "掉杯或翻倒",
                    "detect_hint": "掉杯或翻倒",
                    "confirm_mode": "consecutive",
                    "confirm_polls": 2,
                    "confirm_interval_s": 0.001,
                    "decision_mode": "rule",
                    "estop_nav": True,
                    "actions": ["manual", "abort"],
                    "default_action": "manual",
                    "max_retries": 0,
                }
            },
            failure_detection_mode="active",
            anomaly_poll_interval_s=0.0,
            anomaly_watch_during_wait=False,
            default_failure_cases=("object_dropped",),
        )
        rt.ports.llm.inner.verify_completion = lambda _p: {"completed": False}
        rt.ports.nav.inner.cancel = lambda _rid="", _tok="": True

        # 模拟：前 2 轮正常拿杯 -> 第 3 轮短暂遮挡误报(1/2) -> 第 4 轮恢复正常(解锁) ->
        # 第 5 轮继续正常 -> 第 6 轮真掉地(1/2) -> 第 7 轮防抖复核仍保留第 6 轮的掉前 PAST 证据并确认(2/2)。
        scripted = [
            "none",
            "none",
            "object_dropped",
            "none",
            "none",
            "object_dropped",
            "object_dropped",
        ]
        seen: list[tuple[str, list[str]]] = []

        class ReplayDropAnomaly:
            def detect_anomaly(self, payload: dict) -> dict:
                idx = len(seen)
                now_img = str(payload["observation"]["images"]["head"])
                past_imgs = [img for _, img in payload["history"]]
                seen.append((now_img, past_imgs))
                verdict = scripted[idx] if idx < len(scripted) else "none"
                return {"anomaly": verdict, "reason": f"poll-{idx + 1}"}

        rt.ports.anomaly_llm = _Counting(ReplayDropAnomaly())
        summary = Orchestrator(rt).run_cup("拿铁", "floor-drop-freeze")
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["abort_reason"], "manual_intervention_required:prepare_cup:object_dropped")
        self.assertEqual(len(seen), 7)

        # 第 3 轮触发 1/2 疑似后，第 4 轮复核必须拿到与第 3 轮完全一致的冻结 PAST，且不包含第 3 轮的 NOW 帧。
        now3, past3 = seen[2]
        now4, past4 = seen[3]
        self.assertNotEqual(now3, now4)
        self.assertTrue(past3)
        self.assertEqual(past4, past3)
        self.assertNotIn(now3, past4)

        # 第 4 轮返回 none 后必须解锁，后续第 6 轮 PAST 会更新纳入更新的过程帧。
        now6, past6 = seen[5]
        self.assertNotEqual(past6, past3)
        self.assertIn(seen[4][0], past6)

        # 第 6 轮掉地触发 1/2 后，第 7 轮复核同样冻结第 6 轮掉前 PAST（不被掉完后的空手帧 now6 挤出）。
        now7, past7 = seen[6]
        self.assertNotEqual(now6, now7)
        self.assertEqual(past7, past6)
        self.assertNotIn(now6, past7)

    def test_vision_archive_separates_same_day_orders_without_colon(self) -> None:
        from PIL import Image
        from starbucks_agent.clients import AnomalyLlmRemote

        buf = io.BytesIO()
        Image.new("RGB", (32, 32), (80, 120, 160)).save(buf, format="JPEG", quality=80)
        tiny = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        evidence = {"images": {"head": tiny}}

        with scratch_directory() as folder:
            anom = AnomalyLlmRemote(
                "https://generativelanguage.googleapis.com", 5.0,
                api_key="k", model="gemini-robotics-er-2-preview", provider="gemini",
                archive_dir=str(folder),
            )
            llm = LlmRemote(
                "https://api.deepseek.com", 5.0,
                api_key="k", model="deepseek-flash",
                archive_dir=str(folder),
            )
            try:
                for rid in ("ORD-20261207-0001-81f0:afca4e", "ORD-20261207-0002-3dd6:d9120a"):
                    payload = {"run_id": rid, "cup": "cup001", "step": "prepare_cup", "poll_index": 1}
                    anom._archive_anomaly(payload, evidence, {"anomaly": "none", "reason": "ok"})
                    llm._archive_vision(payload, evidence, {"completed": False, "reason": "ok"})
            finally:
                anom.close()
                llm.close()

            jpgs = sorted(p.name for p in folder.glob("*.jpg"))
            jsons = sorted(p.name for p in folder.glob("*.json"))
            self.assertEqual(len(jpgs), 4)
            self.assertEqual(len(jsons), 4)
            for name in jpgs + jsons:
                self.assertNotIn(":", name)
            self.assertTrue(any("0001" in n and "_anom_p001.jpg" in n for n in jpgs))
            self.assertTrue(any("0002" in n and "_anom_p001.jpg" in n for n in jpgs))

    def test_channel2_deepseek_shortcut_and_separate_highres_mode(self) -> None:
        from PIL import Image
        from starbucks_agent.clients import AnomalyLlmRemote, _Counting
        from starbucks_agent.config import Endpoints

        # 1) 验证 config 快捷切换：保留 Gemini 地址/模型/密钥时，仅将 provider 改为 deepseek 即可自动复用上方 DeepSeek 配置。
        base_cfg = Config(
            impl="remote",
            endpoints=Endpoints(llm="https://api.deepseek.com"),
            llm_model="deepseek-flash",
            llm_api_key="sk-deepseek-key",
            failure_detection_mode="active",
            anomaly_llm_provider="deepseek",
            anomaly_llm_url="https://generativelanguage.googleapis.com",
            anomaly_llm_model="gemini-robotics-er-2-preview",
            anomaly_llm_api_key="AQ.gemini-key",
            anomaly_llm_image_mode="auto",
        )
        self.assertEqual(base_cfg.effective_anomaly_llm_url, "https://api.deepseek.com")
        self.assertEqual(base_cfg.effective_anomaly_llm_model, "deepseek-flash")
        self.assertEqual(base_cfg.effective_anomaly_llm_api_key, "sk-deepseek-key")
        self.assertEqual(base_cfg.effective_anomaly_llm_image_mode, "separate")

        # 显式强制 montage 覆盖 auto；切回 gemini 自动恢复 Gemini 配置与拼图模式。
        self.assertEqual(
            replace(base_cfg, anomaly_llm_image_mode="montage").effective_anomaly_llm_image_mode,
            "montage",
        )
        gem_cfg = replace(base_cfg, anomaly_llm_provider="gemini")
        self.assertEqual(gem_cfg.effective_anomaly_llm_url, "https://generativelanguage.googleapis.com")
        self.assertEqual(gem_cfg.effective_anomaly_llm_model, "gemini-robotics-er-2-preview")
        self.assertEqual(gem_cfg.effective_anomaly_llm_api_key, "AQ.gemini-key")
        self.assertEqual(gem_cfg.effective_anomaly_llm_image_mode, "montage")

        # 2) 验证 AnomalyLlmRemote 走 DeepSeek separate 模式时：自动带 thinking=disabled + 发多张独立图 + 正常归档。
        def make_jpeg_url(w: int, h: int, color: tuple[int, int, int]) -> str:
            # 加入纹理确保 JPEG base64 长度超过 24KB（与真实相机帧一致），从而真实触发通道 1 的 400px 缩略逻辑。
            img = Image.effect_noise((w, h), 40.0).convert("RGB")
            tint = Image.new("RGB", (w, h), color)
            img = Image.blend(img, tint, 0.35)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        img_hires_past = make_jpeg_url(1200, 675, (40, 100, 200))
        img_hires_now = make_jpeg_url(1200, 675, (200, 120, 60))

        with scratch_directory() as folder:
            ds_anom = AnomalyLlmRemote.from_config(replace(base_cfg, vision_archive_dir=str(folder)))
            try:
                self.assertEqual(ds_anom.provider, "openai")
                self.assertEqual(ds_anom.model, "deepseek-flash")
                self.assertEqual(ds_anom.image_mode, "separate")
                captured: list[tuple[str, dict]] = []

                def fake_ds_post(path: str, body: dict):
                    captured.append((path, body))
                    return {
                        "choices": [{
                            "message": {
                                "content": '{"anomaly":"object_dropped","reason":"PAST有杯，NOW手空且桌无杯"}'
                            }
                        }]
                    }

                ds_anom.http.post = fake_ds_post
                res = ds_anom.detect_anomaly({
                    "run_id": "ORD-20261207-0003-abcd:123456",
                    "cup": "cup001",
                    "step": "prepare_cup",
                    "poll_index": 2,
                    "instruction": "取杯贴标",
                    "elapsed_s": 19.0,
                    "cases": {"object_dropped": "掉地上"},
                    "observation": {"images": {"head": img_hires_now}},
                    "history": [("PAST 0s", img_hires_past), ("PAST 14s", img_hires_past)],
                })
                self.assertEqual(res["anomaly"], "object_dropped")
                self.assertEqual(captured[0][0], "/chat/completions")
                req_body = captured[0][1]
                self.assertEqual(req_body.get("thinking"), {"type": "disabled"})
                user_content = req_body["messages"][1]["content"]
                img_items = [c for c in user_content if c.get("type") == "image_url"]
                txt_items = [c["text"] for c in user_content if c.get("type") == "text"]
                self.assertEqual(len(img_items), 3)  # 2 张独立 PAST + 1 张独立 NOW
                self.assertTrue(any("历史帧 #2 (PAST 14s)" in t for t in txt_items))
                self.assertTrue(any("当前最新画面 (NOW)" in t for t in txt_items))

                # 归档仍生成便于人工复盘的单张拼图与 JSON（带 image_mode=separate）。
                meta_files = list(folder.glob("*_anom_p002.json"))
                self.assertEqual(len(meta_files), 1)
                meta_obj = json.loads(meta_files[0].read_text(encoding="utf-8"))
                self.assertEqual(meta_obj["image_mode"], "separate")
                self.assertEqual(len(list(folder.glob("*_anom_p002.jpg"))), 1)
            finally:
                ds_anom.close()

        # 3) 验证 engine 在 separate 模式下为通道 2 保留 1200px 高清历史帧（不缩成 400px），而通道 1 仍走缩略图。
        rt = make_visual_runtime()
        rt.cfg = replace(
            rt.cfg,
            navigation_enabled=True,
            recovery_enabled=True,
            recovery={
                "object_dropped": {
                    "description": "掉杯",
                    "detect_hint": "掉杯",
                    "confirm_mode": "consecutive",
                    "confirm_polls": 2,
                    "confirm_interval_s": 0.001,
                    "decision_mode": "rule",
                    "estop_nav": True,
                    "actions": ["manual", "abort"],
                    "default_action": "manual",
                    "max_retries": 0,
                }
            },
            failure_detection_mode="active",
            anomaly_poll_interval_s=0.0,
            anomaly_watch_during_wait=False,
            default_failure_cases=("object_dropped",),
        )
        hires_stamps = count(1)

        def hires_cam(step, timeout_s):
            idx = next(hires_stamps)
            return Observation(images={"head": make_jpeg_url(1200, 675, (idx * 20 % 255, 80, 120))}, timestamp_ms=idx * 1000)

        rt.ports.camera.inner.frame = hires_cam
        ch1_past_widths: list[int] = []
        anom_past_widths: list[int] = []

        def fake_ch1(p):
            for _, data_url in p.get("history") or []:
                raw = base64.b64decode(data_url.split(",", 1)[1])
                with Image.open(io.BytesIO(raw)) as im:
                    ch1_past_widths.append(im.width)
            return {"completed": False}

        class SeparateHiresProbe:
            image_mode = "separate"
            model = "deepseek-flash"

            def __init__(self) -> None:
                self.calls = 0

            def detect_anomaly(self, payload: dict) -> dict:
                self.calls += 1
                for _, data_url in payload.get("history") or []:
                    raw = base64.b64decode(data_url.split(",", 1)[1])
                    with Image.open(io.BytesIO(raw)) as im:
                        anom_past_widths.append(im.width)
                return {"anomaly": "object_dropped" if self.calls >= 2 else "none", "reason": "test"}

        rt.ports.llm.inner.verify_completion = fake_ch1
        rt.ports.nav.inner.cancel = lambda _rid="", _tok="": True
        rt.ports.anomaly_llm = _Counting(SeparateHiresProbe())
        summary = Orchestrator(rt).run_cup("拿铁", "hires-separate-cup")
        self.assertFalse(summary["ok"])
        self.assertTrue(anom_past_widths and all(w == 1200 for w in anom_past_widths))
        self.assertTrue(ch1_past_widths and all(w <= 400 for w in ch1_past_widths))


if __name__ == "__main__":
    unittest.main()

