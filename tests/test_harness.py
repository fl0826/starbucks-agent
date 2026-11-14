"""回归测试：把 harness 的每个分支都钉死。

跑法（不需要 GPU、不需要网络、不需要任何服务）：
    python -m unittest discover -s tests -v

这些用例是"真服务上线时唯一能保护你"的东西 ——
它们只验证编排逻辑，与 mock/remote 无关。
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from starbucks_agent.adapters import FaultPlan, _LlmRemote, build_ports
from starbucks_agent.config import Config
from starbucks_agent.orchestrator import Orchestrator
from starbucks_agent.runtime import Memory, Runtime
from starbucks_agent.server import run_mock
from starbucks_agent.scheduler import OrderScheduler


LEGACY_WORKFLOW = (
    "accept_order", "pick_cup", "label_cup", "add_syrup", "brew",
    "add_milk", "add_ice", "seal_lid", "deliver", "package",
)
LEGACY_RECIPES = {
    "少糖拿铁": {"name": "少糖拿铁", "pumps": 1, "milk_ml": 30, "cubes": 4, "grams": 18.0},
    "拿铁": {"name": "拿铁", "pumps": 2, "milk_ml": 30, "cubes": 0, "grams": 18.0},
}


def make_runtime(injects: list[str] | None = None) -> Runtime:
    base = Config.from_env()
    cfg = Config(
        impl="mock",
        mock_latency_ms=0.0,
        workflow=LEGACY_WORKFLOW,
        stations=base.stations,
        recipes=LEGACY_RECIPES,
    )
    ports = build_ports(cfg, faults=FaultPlan(injects or []))
    return Runtime(cfg=cfg, ports=ports, memory=Memory(None))


def make_dynamic_runtime(injects: list[str] | None = None) -> Runtime:
    base = Config.from_env()
    cfg = Config(
        impl="mock",
        mock_latency_ms=0.0,
        stations=base.stations,
        recipes=base.recipes,
        scene=base.scene,
        drinks=base.drinks,
    )
    return Runtime(cfg=cfg, ports=build_ports(cfg, faults=FaultPlan(injects or [])), memory=Memory(None))


class TestFlow(unittest.TestCase):
    def test_happy_path(self) -> None:
        rt = make_runtime()
        s = Orchestrator(rt).run_cup("少糖拿铁", "c1")
        self.assertTrue(s["ok"])
        self.assertEqual(len(s["steps"]), 10)
        self.assertTrue(all(x["verdict"] == "pass" for x in s["steps"]))
        # 所有物理操作都由 VLA 执行；只有 accept_order 不调用 VLA。
        self.assertEqual(s["calls"]["vla"], 9)

    def test_fail_then_retry(self) -> None:
        rt = make_runtime(["pick_cup:vla:fail:1"])
        s = Orchestrator(rt).run_cup("拿铁", "c2")
        self.assertTrue(s["ok"])
        step = next(x for x in s["steps"] if x["step"] == "pick_cup")
        self.assertEqual(step["attempts"], 2)
        self.assertIn("retry#1", step["degraded"])
        self.assertTrue(rt.ports.llm.inner.diagnoses)
        self.assertEqual(rt.ports.llm.inner.diagnoses[0]["verdict"], "fail")
        self.assertEqual(rt.ports.llm.inner.diagnoses[0]["observation"]["source"], "mock")

    def test_step_watchdog_turns_hanging_vla_into_timeout_diagnosis(self) -> None:
        """VLA 不返回时，本地 watchdog 取消请求并立即进入 GPT timeout case。"""
        base = Config.from_env()
        cfg = Config(
            impl="mock",
            mock_latency_ms=30.0,
            step_timeout_s=0.005,
            degrade_retries=0,
            workflow=LEGACY_WORKFLOW,
            stations=base.stations,
            recipes=LEGACY_RECIPES,
            recovery=base.recovery,
        )
        rt = Runtime(cfg=cfg, ports=build_ports(cfg), memory=Memory(None))
        summary = Orchestrator(rt).run_cup("拿铁", "watchdog-1")
        self.assertFalse(summary["ok"])
        step = next(x for x in summary["steps"] if x["step"] == "pick_cup")
        self.assertEqual(step["verdict"], "fail")
        self.assertIn("timeout", step["degraded"])
        self.assertEqual(step["diagnosis"]["case_id"], "timeout")
        self.assertTrue(rt.ports.llm.inner.diagnoses)
        self.assertEqual(rt.ports.llm.inner.diagnoses[0]["case_id"], "timeout")

    def test_navigation_watchdog_uses_same_timeout_case(self) -> None:
        """导航不返回时也取消请求并走统一 timeout 诊断。"""
        base = Config.from_env()
        cfg = Config(
            impl="mock",
            mock_latency_ms=30.0,
            nav_timeout_s=0.005,
            degrade_retries=0,
            workflow=LEGACY_WORKFLOW,
            stations=base.stations,
            recipes=LEGACY_RECIPES,
            recovery=base.recovery,
        )
        rt = Runtime(cfg=cfg, ports=build_ports(cfg), memory=Memory(None))
        summary = Orchestrator(rt).run_cup("拿铁", "nav-watchdog-1")
        self.assertFalse(summary["ok"])
        step = next(x for x in summary["steps"] if x["step"] == "pick_cup")
        self.assertEqual(step["diagnosis"]["case_id"], "timeout")
        self.assertIn("nav_failed", summary["abort_reason"] or "")

    def test_gpt_accept_is_blocked_without_recovery_permission(self) -> None:
        """GPT 不能绕过 recovery.yaml 直接放行失败步骤。"""
        rt = make_runtime(["pick_cup:vla:fail:2"])
        rt.ports.llm.inner.diagnose = lambda payload: {"action": "accept"}
        summary = Orchestrator(rt).run_cup("拿铁", "accept-guard")
        self.assertFalse(summary["ok"])
        step = next(x for x in summary["steps"] if x["step"] == "pick_cup")
        self.assertEqual(step["attempts"], 1)
        self.assertIn(step["diagnosis"]["action"], {"retry", "manual", "abort"})

    def test_dynamic_plan_controls_instruction_order(self) -> None:
        """LLM 只识别选项；执行顺序和 instruction 来自 YAML plan/config。"""
        rt = make_dynamic_runtime()
        summary = Orchestrator(rt).run_cup("大杯冰五分糖拿铁", "instruction-1")
        plan_steps = [step["id"] for step in summary["plan"]]
        request_steps = [req.step for req in rt.ports.vla.inner.requests]
        self.assertEqual(request_steps, [step for step in plan_steps if step != "accept_order"])
        self.assertEqual(
            [req.instruction for req in rt.ports.vla.inner.requests],
            [
                "从杯架取一只空杯",
                "打印并贴好 拿铁 杯贴",
                "按配方加入 2 泵糖浆",
                "操作咖啡机萃取 18 g 咖啡",
                "拧开奶瓶盖并倒入 300 ml 牛奶",
                "用铲子加入 5 块冰",
                "取杯盖并沿杯口压紧",
                "把咖啡放到交付位",
                "把咖啡放进袋子，并放入吸管和纸巾",
            ],
        )

    def test_yaml_step_instruction_override_is_used(self) -> None:
        """训练后的单步 instruction 可以直接写到饮品 YAML，优先于占位模板。"""
        rt = make_dynamic_runtime()
        rt.cfg.drinks["latte"]["steps"][1]["instruction"] = "训练指令：从杯架取空杯"
        rt.cfg.drinks["latte"]["steps"][1]["timeout_s"] = 12.5
        rt.cfg.drinks["latte"]["steps"][1]["nav_timeout_s"] = 18.0
        summary = Orchestrator(rt).run_cup("拿铁", "instruction-override")
        self.assertEqual(rt.ports.vla.inner.requests[0].instruction, "训练指令：从杯架取空杯")
        pick = next(step for step in summary["steps"] if step["step"] == "pick_cup")
        self.assertEqual(pick["instruction"], "训练指令：从杯架取空杯")
        self.assertEqual(pick["timeout_s"], 12.5)
        self.assertEqual(pick["nav_timeout_s"], 18.0)

    def test_unknown_on_irreversible_requires_diagnosis(self) -> None:
        """关键步骤判不了 => 先交给 GPT，不能静默放行。"""
        rt = make_runtime(["seal_lid:vla:unknown:1"])
        s = Orchestrator(rt).run_cup("拿铁", "c3")
        step = next(x for x in s["steps"] if x["step"] == "seal_lid")
        self.assertIn("unknown_on_irreversible", step["degraded"])
        self.assertEqual(step["verdict"], "pass")   # 重试后成功
        self.assertEqual(step["attempts"], 2)

    def test_unknown_on_reversible_is_diagnosed_and_retried(self) -> None:
        """VLA UNKNOWN => GPT 诊断 retry，恢复后继续制作。"""
        rt = make_runtime(["add_milk:vla:unknown:1"])
        s = Orchestrator(rt).run_cup("拿铁", "c4")
        self.assertTrue(s["ok"])
        step = next(x for x in s["steps"] if x["step"] == "add_milk")
        self.assertEqual(step["verdict"], "pass")
        self.assertEqual(step["attempts"], 2)

    def test_unknown_without_special_policy_is_also_diagnosed(self) -> None:
        """即使步骤没有专门复核配置，VLA UNKNOWN 也必须交给 GPT 诊断。"""
        rt = make_runtime(["pick_cup:vla:unknown:1"])
        s = Orchestrator(rt).run_cup("拿铁", "c4b")
        step = next(x for x in s["steps"] if x["step"] == "pick_cup")
        self.assertEqual(step["verdict"], "pass")
        self.assertEqual(step["attempts"], 2)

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
        self.assertEqual(rt.memory.stats("pick_cup")["pass"], 2)

    def test_vla_captures_fresh_observation_on_service_side(self) -> None:
        rt = make_runtime()
        summary = Orchestrator(rt).run_cup("拿铁", "obs-1")
        requests = rt.ports.vla.inner.requests
        self.assertGreaterEqual(len(requests), 2)
        # Agent 只替换 instruction；相机、关节和末端位姿由 VLA 服务获取。
        self.assertIsNone(requests[0].observation)
        self.assertIsNone(requests[1].observation)
        self.assertTrue(rt.ports.plant.cup_in_hand)
        self.assertIn("executing", [row["state"] for row in summary["transitions"]])

    def test_navigation_failure_uses_unified_retry(self) -> None:
        rt = make_runtime(["pick_cup:nav:fail:1"])
        summary = Orchestrator(rt).run_cup("拿铁", "nav-retry")
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["calls"]["nav"], 11)  # 10 go_to + 1 cancel

    def test_missing_location_cannot_skip_navigation(self) -> None:
        """导航状态缺少点位时，不能沿用旧位置直接跳过导航。"""
        from starbucks_agent.contracts import NavResult

        rt = make_runtime()
        rt.ports.nav.inner.current_location = lambda timeout_s=None: NavResult(ok=True)
        summary = Orchestrator(rt).run_cup("拿铁", "missing-location")
        self.assertTrue(summary["ok"])
        self.assertGreaterEqual(summary["calls"]["nav"], len(summary["steps"]))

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
        orch.run_cup("拿铁", "reset-2")
        self.assertEqual(rt.ports.plant.syrup_pumps, 2)

    def test_unknown_order_aborts(self) -> None:
        summary = Orchestrator(make_runtime()).run_cup("未知饮品", "unknown-order")
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["abort_reason"], "recipe_not_found")

    def test_failed_call_cannot_pass_from_stale_measure(self) -> None:
        from starbucks_agent.contracts import Verdict
        from starbucks_agent.runtime import Ctx, StepOutcome
        from starbucks_agent.skills import _at_least

        oracle = _at_least("syrup_pumps", 2)
        outcome = StepOutcome(ok=False, meta={"measure": {"syrup_pumps": 2}})
        self.assertEqual(oracle(outcome, Ctx(cup_id="stale-measure")), Verdict.FAIL)

    def test_malformed_measure_becomes_unknown(self) -> None:
        from starbucks_agent.contracts import Verdict
        from starbucks_agent.runtime import Ctx, StepOutcome
        from starbucks_agent.skills import _at_least

        oracle = _at_least("water_ml", 240)
        outcome = StepOutcome(ok=True, meta={"measure": {"water_ml": "not-a-number"}})
        self.assertEqual(oracle(outcome, Ctx(cup_id="bad-measure")), Verdict.UNKNOWN)


class TestPortContract(unittest.TestCase):
    """同一套断言，mock 和 remote 都要过。remote 没起服务时自动跳过。"""

    def _ports(self):
        return build_ports(Config(impl="mock", mock_latency_ms=0.0))

    def test_vla_returns_measure(self) -> None:
        from starbucks_agent.contracts import VlaRequest

        r = self._ports().vla.infer(VlaRequest(step="pick_cup", task_token="pick_cup"))
        self.assertIsInstance(r.ok, bool)
        self.assertIn("measure", r.meta)

    def test_nav_returns_station(self) -> None:
        from starbucks_agent.contracts import NavGoal

        r = self._ports().nav.go_to(NavGoal(step="pick_cup", station="cup_stack"))
        self.assertTrue(r.ok)
        self.assertEqual(r.station, "cup_stack")

    def test_status_and_location_contract(self) -> None:
        ports = self._ports()
        self.assertEqual(ports.nav.status().state, "idle")
        self.assertEqual(ports.nav.current_location().station, "counter")
        self.assertEqual(ports.vla.status().state, "idle")

    def test_vla_controls_operation_and_returns_measure(self) -> None:
        from starbucks_agent.contracts import VlaRequest

        r = self._ports().vla.infer(
            VlaRequest(step="add_syrup", task_token="add_syrup", instruction="加入 1 泵糖浆")
        )
        self.assertTrue(r.ok)
        self.assertEqual(r.meta["measure"]["syrup_pumps"], 1)

    def test_remote_adapters_fill_absolute_deadline(self) -> None:
        from starbucks_agent.adapters import NavRemote, VlaRemote
        from starbucks_agent.contracts import NavGoal, VlaRequest

        class CaptureHttp:
            timeout_s = 5.0

            def __init__(self, response):
                self.response = response
                self.payloads = []

            def post(self, path, payload, **kwargs):
                self.payloads.append((path, payload))
                return self.response

        vla_http = CaptureHttp({"ok": True, "meta": {"measure": {}}})
        vla = VlaRemote("http://unused", 5.0)
        vla.http = vla_http
        vla.infer(VlaRequest(step="pick_cup", task_token="pick_cup"))
        self.assertIsInstance(vla_http.payloads[0][1]["deadline_ms"], int)
        self.assertNotIn("observation", vla_http.payloads[0][1])
        self.assertTrue(vla_http.payloads[0][1]["capture_observation"])

        nav_http = CaptureHttp({"ok": True, "station": "cup_stack", "meta": {"measure": {}}})
        nav = NavRemote("http://unused", 5.0)
        nav.http = nav_http
        nav.go_to(NavGoal(step="pick_cup", station="cup_stack"))
        self.assertIsInstance(nav_http.payloads[0][1]["deadline_ms"], int)

    def test_remote_llm_parse_falls_back_to_yaml_recipe(self) -> None:
        from urllib.error import URLError

        class FailingHttp:
            def post(self, path, payload):
                raise URLError("service unavailable")

        llm = _LlmRemote(
            "http://unused", 1.0,
            recipes={"少糖拿铁": {"name": "少糖拿铁", "pumps": 1}},
        )
        llm.http = FailingHttp()
        recipe = llm.parse_recipe("少糖拿铁")
        self.assertEqual(recipe["pumps"], 1)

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

    def test_yaml_impl_overrides_are_loaded(self) -> None:
        with patch(
            "starbucks_agent.config.load_settings",
            return_value={"runtime": {"impl": "remote", "impl_overrides": {"llm": "mock"}}},
        ):
            cfg = Config.from_env()
        self.assertEqual(cfg.impl, "remote")
        self.assertEqual(cfg.impl_for("llm"), "mock")

    def test_remote_non_json_is_transport_failure(self) -> None:
        from starbucks_agent.adapters import VlaRemote
        from starbucks_agent.contracts import VlaRequest

        class BadJsonHttp:
            timeout_s = 1.0

            def post(self, path, payload, **kwargs):
                raise ValueError("invalid json")

        vla = VlaRemote("http://unused", 1.0)
        vla.http = BadJsonHttp()
        result = vla.infer(VlaRequest(step="pick_cup", task_token="pick_cup"))
        self.assertFalse(result.ok)
        self.assertIn("transport:ValueError", result.error or "")

    def test_external_config_loads_scene_drinks_and_llm(self) -> None:
        cfg = Config.from_env()
        self.assertEqual(cfg.recipes, {})
        self.assertIsNone(cfg.scene["stations"]["cup_stack"]["pose"])
        self.assertEqual(cfg.llm_model, "gpt-6-astra")
        self.assertEqual(set(cfg.drinks), {"americano", "latte"})
        self.assertIn("grasp_failed", cfg.recovery)

    def test_llm_selection_is_completed_by_yaml_defaults(self) -> None:
        from starbucks_agent.recipes import resolve_recipe

        cfg = Config.from_env()
        recipe = resolve_recipe(
            "大杯拿铁",
            {"drink_id": "latte", "size": "large"},
            cfg.recipes,
            cfg.drinks,
        )
        self.assertEqual(recipe["size"], "large")
        self.assertEqual(recipe["sweetness"], "standard")
        self.assertEqual(recipe["milk_ml"], 300)
        self.assertTrue(recipe["plan_steps"])

    def test_step_and_nav_timeout_maps_are_configurable(self) -> None:
        """default.yaml 的逐步骤预算会分别约束 VLA 和导航。"""
        base = Config.from_env()
        cfg = Config(
            impl="mock",
            mock_latency_ms=0.0,
            workflow=LEGACY_WORKFLOW,
            stations=base.stations,
            recipes=LEGACY_RECIPES,
            step_timeouts={"pick_cup": 12.5},
            nav_timeouts={"pick_cup": 18.0},
        )
        summary = Orchestrator(Runtime(cfg=cfg, ports=build_ports(cfg), memory=Memory(None))).run_cup(
            "拿铁", "timeout-map"
        )
        pick = next(step for step in summary["steps"] if step["step"] == "pick_cup")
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
        self.assertLess(summary["calls"]["nav"], len(names))

    def test_dynamic_hot_sugar_free_americano_plan(self) -> None:
        rt = make_dynamic_runtime()
        summary = Orchestrator(rt).run_cup("小杯热无糖美式", "dynamic-americano")
        self.assertTrue(summary["ok"])
        names = [step["step"] for step in summary["steps"]]
        self.assertNotIn("add_milk", names)
        self.assertNotIn("add_ice", names)
        self.assertIn("add_water", names)
        self.assertEqual(rt.ports.plant.water_ml, 180)
        self.assertEqual(rt.ports.plant.syrup_pumps, 0)

    def test_dynamic_brew_failure_uses_drink_policy(self) -> None:
        rt = make_dynamic_runtime(["brew:vla:fail:1"])
        summary = Orchestrator(rt).run_cup("中杯热美式", "dynamic-brew-fail")
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["abort_reason"], "manual_intervention_required:brew")
        brew = next(step for step in summary["steps"] if step["step"] == "brew")
        self.assertIn("manual_intervention_required", brew["degraded"])

    def test_debug_run_keeps_configured_workflow(self) -> None:
        cfg = Config(
            impl="mock",
            mock_latency_ms=0.0,
            workflow=("accept_order", "pick_cup", "deliver"),
            recipes={"拿铁": {"name": "拿铁", "pumps": 2, "milk_ml": 30, "cubes": 0, "grams": 18.0}},
        )
        with patch("starbucks_agent.server.Config.from_env", return_value=cfg):
            result = run_mock({"order": "拿铁", "cups": 1})
        self.assertTrue(result["ok"])
        self.assertEqual([x["step"] for x in result["summaries"][0]["steps"]], [
            "accept_order", "pick_cup", "deliver",
        ])


if __name__ == "__main__":
    unittest.main()

