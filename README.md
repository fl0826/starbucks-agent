# starbucks-agent

星尘智能机器人在星巴克咖啡场景中的 Agent/Harness 初版。当前只负责流程编排；导航、VLA 和 LLM 通过端口接入，具体设备动作由 VLA 控制机器人完成。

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
python -m starbucks_agent --cups 1 --inject brew:vla:timeout:5
```

格式：`步骤:端口:结果[:次数]`，结果为 `ok | fail | unknown | timeout`。

## 目录

```text
starbucks_agent/
  starbucks_agent/       Python 包
  tests/                回归测试
  runs/                 本地运行输出（自动生成，不提交）
  web/                  本地调试页面
  README.md             使用说明
  docs/INTERFACE.md     交付导航/VLA/LLM 的接口协议
  docs/DESIGN.md        设计约束
  config/default.yaml   运行参数和服务地址
  config/scene.yaml     场景工作站和点位
  config/drinks/        饮品、选项、动态步骤和恢复策略
  pyproject.toml
```

主要模块：

- `contracts.py`：VLA、导航、LLM 端口契约
- `adapters.py`：mock、HTTP remote、故障注入
- `skills.py`：当前流程步骤和每步完成判定
- `recipes.py`：订单解析和动态饮品计划
- `config/default.yaml`：运行参数和服务地址
- `config/scene.yaml`：场景工作站、点位和能力
- `config/drinks/*.yaml`：饮品选项、配方、步骤和失败策略
- `orchestrator.py`：导航、执行、重试、失败中止
- `runtime.py`：上下文、记忆、复核队列
- `server.py`：本地调试页面和运行 API

`tests/` 只验证 Harness 和 mock 契约；`web/` 是调试页面；`runs/` 保存 CLI 生成的杯次 JSON 和记忆文件。

接口交付见 [`docs/INTERFACE.md`](docs/INTERFACE.md)，设计约束见 [`docs/DESIGN.md`](docs/DESIGN.md)。

## 当前 Harness 闭环

现在每个动作步骤都经过显式状态机：

```text
RECEIVING → PLANNING → NAVIGATING → INFERENCING → EXECUTING
                                     ↑              ↓
                                RECOVERING ← VERIFYING
                                      ↓
                               DONE / ABORTED
```

VLA 每次收到当前步骤 instruction、上一轮 observation 和短动作 horizon；执行结果应返回
`meta.measure` 或 `meta.uncertain`。Harness 在动作后保存新的 observation，下一步不会复用旧观测。
有可靠 measure 时由 Python oracle 快速判定；VLA 返回 UNKNOWN 或缺少 measure 时调用 LLM `diagnose`。连续成功的步骤会
降低周期性 LLM 审计频率，出现失败或 UNKNOWN 会立即恢复为高频审计。

多个订单先进入 `OrderScheduler` 队列。共享单机资源时默认串行执行；失败订单可以按配置有限重排队，
最终失败会暂停队列，调用方确认后再恢复。

增加饮品：复制 `config/drinks/` 下的 YAML，填写 `options`、`defaults`、`sizes`、配料映射和 `steps`。订单会按饮品选项动态生成步骤。导航点位编辑 `config/scene.yaml`，实际位姿以现场配置为准。接口测试 API key 直接填写 `services.llm.api_key`；该 key 上传 GitHub 后必须作废。

实现切换直接编辑 `config/default.yaml` 的 `runtime`：修改全局 `impl`，或取消注释 `impl_overrides` 中的端口。端口名为 `nav`、`vla`、`llm`。没有页面或 CLI 显式选择时，环境变量才作为临时覆盖。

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
$env:COFFEE_VLA_MODEL = "真实VLA模型名"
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
- LLM：`POST /parse_recipe`、`/diagnose`、`/review`

导航和 VLA 请求都应带 `step`；动作响应都应带 `meta.measure`。

## 第一版部署边界

第一版按三个进程部署：Agent/Harness、VLA 服务、导航服务；GPT-6-Astra 作为 Agent 调用的 LLM 服务，暂时不需要和 Agent 合并进同一个进程。Agent 只保存编排状态、订单步骤、观测和恢复记录，VLA 服务负责用同一个模型根据不同 `instruction` 生成并执行当前子任务，导航服务负责站点移动。

把 `runtime.impl` 改成 `remote` 会让 `nav`、`vla`、`llm` 全部走 HTTP；`services.vla.url`、`services.nav.url` 和 `services.llm.url` 指向真实服务即可。若只联调一个端口，可以保留全局 `mock`，在 `runtime.impl_overrides` 中单独写 `vla: remote` 或 `nav: remote`。这只是传输层切换，真实服务仍必须实现 `docs/INTERFACE.md` 中的请求字段、`/cancel` 和返回的 `meta.measure`/`observation` 契约。

配置中的场景位姿、工作站能力、饮品数量、VLA horizon、instruction 模板和默认服务地址都是可替换的初始参数。部署到 Linux 或 macOS 时只需使用 Python 3.11+，在项目目录执行 `python -m pip install -e .`，再通过 `python -m starbucks_agent` 启动；代码使用 `pathlib` 和 YAML 配置，不依赖 Windows 路径或特定 shell。

