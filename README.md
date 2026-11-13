# starbucks-agent

星尘智能机器人在星巴克咖啡场景中的 Agent/Harness 初版。当前只负责流程编排；导航、VLA、设备控制和 LLM 通过端口接入。

## 使用

```powershell
cd D:\桌面\code\starbucks-agent

python -m starbucks_agent --cups 1
python -m starbucks_agent --cups 3
python -m unittest discover -s tests -v
```

启动本地调试页面：

```powershell
python -m starbucks_agent.server --port 8765
```

打开 `http://127.0.0.1:8765`。

也可以临时指定配置或全局实现：

```powershell
python -m starbucks_agent.server --config config/default.yaml --impl mock
```

注入故障：

```powershell
python -m starbucks_agent --cups 1 --inject pick_cup:vla:fail:1
python -m starbucks_agent --cups 1 --inject add_milk:vla:unknown:1
python -m starbucks_agent --cups 1 --inject brew:plc:timeout:5
```

格式：`步骤:端口:结果[:次数]`，结果为 `ok | fail | unknown | timeout`。

## 目录

```text
starbucks_agent/
  starbucks_agent/       Python 包
  tests/                回归测试
  README.md             使用说明
  docs/INTERFACE.md     交付导航/VLA/设备/LLM 的接口协议
  docs/DESIGN.md        设计约束
  config/default.yaml   运行参数、服务地址和兼容配置
  config/scene.yaml     场景工作站和点位
  config/drinks/        饮品、选项、动态步骤和恢复策略
  pyproject.toml
```

主要模块：

- `contracts.py`：VLA、导航、设备、LLM 端口契约
- `adapters.py`：mock、HTTP remote、故障注入
- `skills.py`：当前流程步骤和每步完成判定
- `recipes.py`：订单解析和动态饮品计划
- `config/default.yaml`：运行参数、服务地址和兼容配置
- `config/scene.yaml`：场景工作站、点位和能力
- `config/drinks/*.yaml`：饮品选项、配方、步骤和失败策略
- `orchestrator.py`：导航、执行、重试、失败中止
- `runtime.py`：上下文、记忆、复核队列
- `server.py`：本地调试页面和运行 API

接口交付见 [`docs/INTERFACE.md`](docs/INTERFACE.md)，设计约束见 [`docs/DESIGN.md`](docs/DESIGN.md)。

增加饮品：复制 `config/drinks/` 下的 YAML，填写 `options`、`defaults`、`sizes`、配料映射和 `steps`。订单会按饮品选项动态生成步骤；`workflow.steps` 和 `recipes` 只作为旧配置的兼容回退。导航点位编辑 `config/scene.yaml`。接口测试 API key 直接填写 `services.llm.api_key`；该 key 上传 GitHub 后必须作废。

实现切换直接编辑 `config/default.yaml` 的 `runtime`：修改全局 `impl`，或取消注释 `impl_overrides` 中的端口。端口名为 `nav`、`vla`、`plc`、`llm`。没有页面或 CLI 显式选择时，环境变量才作为临时覆盖。

mock 或 LLM 不可用时，未配置的订单会以 `recipe_not_found` 中止，不会套用默认配方。

## 判定规则

每个服务响应都应提供：

```json
{
  "ok": true,
  "meta": {"measure": {}},
  "error": null
}
```

- `measure`：可验证的完成信号
- `meta.uncertain=true`：服务无法判断
- `PASS`：Harness 根据 `measure` 确认成功
- `FAIL`：Harness 根据 `measure` 确认失败
- `UNKNOWN`：无法判断；关键步骤按失败处理，设置 `need_review` 的步骤进入复核

VLA 负责动作生成和自报结果；最终结束判断由 Harness 的 `measure` 完成信号负责。GPT 不参与正常步骤判定，只在 `UNKNOWN`、异常或复核路径使用。

## 接入真实服务

默认使用 mock。接入 HTTP 服务时，优先修改 `config/default.yaml`：

```yaml
runtime:
  impl: remote
  # impl_overrides:
  #   llm: mock
```

服务地址也在同一个 YAML 的 `services` 中修改。环境变量仍可临时覆盖：

```powershell
$env:COFFEE_IMPL = "remote"
$env:COFFEE_NAV_URL = "http://导航主机:端口"
$env:COFFEE_VLA_URL = "http://VLA主机:端口"
$env:COFFEE_PLC_URL = "http://设备主机:端口"
$env:COFFEE_LLM_URL = "http://LLM主机:端口"
```

也可以只切换一个端口：

```powershell
$env:COFFEE_NAV_IMPL = "remote"
$env:COFFEE_LLM_IMPL = "mock"
```

调试页面还可以单独选择 LLM 使用本地 mock 或 remote，适合导航/VLA 先联调、LLM 后接入的阶段。

端点：

- VLA：`POST /infer`
- 导航：`POST /go_to`
- 设备：`POST /run`
- LLM：`POST /parse_recipe`、`/diagnose`、`/review`

导航、VLA、设备请求都应带 `step`；动作响应都应带 `meta.measure`。

