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
# 用很短的预算验证 watchdog：mock 延迟 50ms，单步 5ms
python -m starbucks_agent --cups 1 --latency 50 --step-timeout 0.005
```

格式：`步骤:端口:结果[:次数]`，结果为 `ok | fail | unknown | timeout`。

## 目录

```text
starbucks-agent/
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
- `runtime.py`：上下文、记忆和账本
- `server.py`：本地调试页面和运行 API

`tests/` 只验证 Harness 和 mock 契约；`web/` 是调试页面；`runs/` 保存 CLI 生成的杯次 JSON 和记忆文件。

接口交付见 [`docs/INTERFACE.md`](docs/INTERFACE.md)，设计约束见 [`docs/DESIGN.md`](docs/DESIGN.md)。

## 当前 Harness 闭环

现在每个订单都经过一条简化的显式状态机；VLA 的推理和观测属于 `EXECUTING` 内部细节：

```text
RECEIVING → PLANNING → NAVIGATING → EXECUTING → VERIFYING
                              ↑          ↓          ↓
                              └──── RECOVERING ─────┘
                                      ↓
                               DONE / ABORTED
```

VLA 每次只收到当前步骤 instruction、task_token 和短动作 horizon；真实 VLA 服务在机器人侧自动读取当前相机、关节和末端位姿。
执行结果可以返回新的 observation、`meta.measure` 或 `meta.uncertain`，但 observation 是验证/诊断信息，不是 Agent 必须传入的视觉输入。
Harness 在动作后保存返回的 observation，下一步只替换 instruction。
有可靠 measure 时由 Python oracle 快速判定；正常 PASS 路径不调用 GPT。只有 FAIL、UNKNOWN、服务异常或 watchdog 超时才读取最新观测并调用 GPT。
每个 VLA 步骤都有独立 watchdog；预算按“配置逐步骤值 → 饮品 YAML 的 `timeout_s` → `runtime.step_timeout_s` 兜底”解析。导航使用同样的 `nav_timeouts` / `nav_timeout_s` 层级。超过当前步骤预算会先发送 `/cancel`，再把结果归为 `timeout` 交给 GPT；不会因为 VLA 或导航服务不返回而无限等待。

多个订单先进入 `OrderScheduler` 队列。共享单机资源时默认串行执行；失败订单可以按配置有限重排队，
最终失败会暂停队列，调用方确认后再恢复。

增加饮品：复制 `config/drinks/` 下的 YAML，填写 `options`、`defaults`、`sizes`、配料映射和 `steps`。订单会按饮品选项动态生成步骤。导航点位编辑 `config/scene.yaml`，实际位姿以现场配置为准。接口测试 API key 直接填写 `services.llm.api_key`；该 key 上传 GitHub 后必须作废。

失败和未知情况的候选恢复动作集中在 `config/recovery.yaml`。GPT 只选择其中的 `case_id/action`，Harness 校验动作并限制重试次数；以后增加“重新定位、重新取杯、掉杯人工介入”等方案时，优先扩展这个文件，不把动作策略散落到编排代码里。

订单解析结果不会直接改写配方数量：LLM 只负责识别饮品和用户给出的选项，Agent 再用对应饮品 YAML 补齐默认值、计算数量并生成最终步骤计划。每杯输出会保存 `recipe` 和 `plan`，方便现场复盘。

每次动作尝试都会进入 `runs/memory.json` 的步骤统计；最终杯次 JSON 里也会带当前步骤的 `pass/fail/unknown/success_rate`。这个 Memory 只服务于复盘和后续策略分析，不是实时机器人状态，也不是数据库。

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
- `UNKNOWN`：无法判断；当前步骤立即交给 GPT 诊断，只有 recovery case 明确允许 `accept` 才能放行，否则重试或暂停人工处理

VLA 负责动作生成和自报结果；最终结束判断由 Harness 的 `measure` 完成信号负责。GPT 不参与正常 PASS 路径，只在 `FAIL`、`UNKNOWN`、异常和 watchdog 超时路径使用。
如果 VLA 返回 `task_status=failed`，Harness 直接归为 FAIL；`running/unknown` 归为 UNKNOWN，不会把“仍在推理”当作完成。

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
$env:COFFEE_STEP_TIMEOUT_S = "30"
$env:COFFEE_NAV_TIMEOUT_S = "30"
```

也可以只切换一个端口：

```powershell
$env:COFFEE_NAV_IMPL = "remote"
$env:COFFEE_LLM_IMPL = "mock"
```

调试页面还可以单独选择 LLM 使用本地 mock 或 remote，适合导航/VLA 先联调、LLM 后接入的阶段。

端点：

- VLA：`GET /status`、`POST /infer`、`POST /cancel`；`/observation` 为可选调试接口
- 导航：`GET /status`、`GET /location`、`POST /go_to`、`POST /cancel`
- LLM：`POST /parse_recipe`、`/diagnose`

导航和 VLA 请求都应带 `step`；动作响应都应带 `meta.measure`。

## 第一版部署边界

第一版按三个进程部署：Agent/Harness、VLA 服务、导航服务；GPT-6-Astra 作为 Agent 调用的 LLM 服务，暂时不需要和 Agent 合并进同一个进程。Agent 只保存编排状态、订单步骤、观测和恢复记录，VLA 服务负责用同一个模型根据不同 `instruction` 生成并执行当前子任务，导航服务负责站点移动。

把 `runtime.impl` 改成 `remote` 会让 `nav`、`vla`、`llm` 全部走 HTTP；`services.vla.url`、`services.nav.url` 和 `services.llm.url` 指向真实服务即可。若只联调一个端口，可以保留全局 `mock`，在 `runtime.impl_overrides` 中单独写 `vla: remote` 或 `nav: remote`。这只是传输层切换，真实服务仍必须实现 `docs/INTERFACE.md` 中的请求字段、`/cancel` 和返回的 `meta.measure`/`observation` 契约。`/infer` 默认不要求 Agent 上传相机图像或上一轮 observation，VLA 服务应自行采集当前视角和位姿。

配置中的场景位姿、工作站能力、饮品数量、VLA horizon、每步超时、instruction 模板和默认服务地址都是可替换的初始参数。训练完成后通常只需要替换 `config/default.yaml` 的 `instructions`；如果某个饮品的单步 instruction 或 timeout 特殊，也可以在该饮品 YAML 的 `steps` 条目中写 `instruction`、`timeout_s`、`nav_timeout_s` 覆盖，不改编排代码。订单步骤顺序仍由对应饮品 YAML 的 `steps` 决定。部署到 Linux 或 macOS 时只需使用 Python 3.11+，在项目目录执行 `python -m pip install -e .`，再通过 `python -m starbucks_agent` 启动；代码使用 `pathlib` 和 YAML 配置，不依赖 Windows 路径或特定 shell。

