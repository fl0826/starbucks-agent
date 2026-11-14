# 服务接口

本项目只负责 Agent/Harness。导航、VLA 和 LLM 在局域网内提供 HTTP 服务；咖啡机、打印、糖浆、冰块和压盖动作由 VLA 控制机器人完成。

服务地址、工作站点位、GPT 模型和接口测试 API key 配置见项目根目录的 `config/default.yaml`。该 key 仅用于测试，上传 GitHub 后必须作废；Harness 只把它放在 LLM 请求的 `Authorization: Bearer ...` 请求头中，不会写入日志。

## 通用规则

执行请求（`/infer`、`/go_to`）必须带：

- `step`：当前流程步骤
- `request_id`：请求唯一 ID
- `deadline_ms`：请求截止时间，Unix 毫秒时间戳
- `cancel_token`：可选取消凭证

取消请求 `/cancel` 至少带 `request_id`，可以附带 `cancel_token`；只读的 `/status` 和 `/location` 是状态查询，可以不带上述执行字段。

响应格式：

```json
{
  "ok": true,
  "request_id": "req-001",
  "meta": {"measure": {}},
  "error": null
}
```

- `ok`：调用是否正常返回，不等于任务完成
- `meta.measure`：Harness 用于完成判断的测量值
- `meta.uncertain=true`：服务无法判断
- `error`：错误类型或错误说明

约定：`ok=false` 时忽略 `meta.measure`，不得用它判定步骤完成；只有 `ok=true` 且测量满足 Skill 条件时才能判定 `PASS`。

服务必须在 `deadline_ms` 到期前结束请求。无法及时结束时返回超时，并支持：

```http
POST /cancel
{"request_id":"req-001","cancel_token":"..."}
```

## 部署拓扑和实现切换

建议把第一版拆成三个服务：

```text
Agent/Harness ──HTTP──> VLA 服务
       │
       ├────HTTP──────> 导航服务
       └────HTTP──────> GPT-6-Astra / LLM 服务
```

默认 mock 运行时可以直接在本机跑通全流程。接入真实服务时，配置可以写成：

```yaml
runtime:
  impl: remote
  step_timeout_s: 30
  nav_timeout_s: 30
  step_timeouts: {pick_cup: 20, brew: 45, add_ice: 30}
  nav_timeouts: {pick_cup: 30, brew: 30, add_ice: 35}
services:
  vla: {url: http://真实-vla:8001, model: single-vla-placeholder}
  nav: {url: http://真实-nav:8002}
  llm: {url: http://真实-llm:8004, model: gpt-6-astra}
```

只替换某一个端口时保留全局 mock，并增加：

```yaml
runtime:
  impl: mock
  impl_overrides:
    vla: remote
    nav: mock
    llm: mock
```

环境变量 `COFFEE_IMPL`、`COFFEE_VLA_IMPL`、`COFFEE_NAV_IMPL`、`COFFEE_LLM_IMPL` 以及对应的 URL/模型变量只用于临时覆盖配置。真实服务至少要实现：VLA 的 `GET /status`、`POST /infer`、`POST /cancel`，导航的 `GET /status`、`GET /location`、`POST /go_to`、`POST /cancel`；VLA 的 `/observation` 是可选调试接口。动作响应应回传 `request_id`、`ok` 和 `meta`。`meta.measure` 用于快速完成判定；无法确认时返回 `meta.uncertain=true`，Harness 才会让 GPT 诊断是否重试、放行、人工复核或终止。

VLA 可以只部署一个模型，通过 `instruction`、`task_token`、`step` 区分取杯、加糖浆、加水、加冰、压盖等子任务。每次 `/infer` 默认只接收当前 instruction 和动作控制字段；VLA 服务应在机器人侧自行读取实时相机、关节和末端位姿。`observation` 不属于必需输入，若调用方提供，只能作为可选上下文；响应可以返回新的观测供 Harness 和 GPT 做验证。如果服务无法提供明确测量值，必须返回 `uncertain`，不能伪造成功。

instruction 的来源是确定的：先按饮品 YAML 的 `steps` 顺序执行，通用模板来自 `config/default.yaml` 的 `instructions`；某个步骤如果在饮品 YAML 的步骤条目中提供 `instruction`，则以该条目为准。LLM 只能识别饮品和选项，不能改写步骤顺序或直接生成新的机器人动作。

## 可替换参数

以下内容目前是为了让 mock 流程跑通而设置的占位值，现场接入前需要替换：

- `config/scene.yaml` 的站点 pose、工作站能力和安全半径；
- `config/drinks/*.yaml` 的杯型、糖度、冰量、配料数量和步骤；
- `config/default.yaml` 的 VLA horizon、重试次数、服务 URL、模型名和 instruction 模板；
- `config/recovery.yaml` 的失败/未知 case、候选动作和最大重试次数；
- mock 返回的 `observation` 与 `measure` 字段。

## 状态和位置响应

导航 `/status` 返回 `{"state":"idle|navigating|error","location":"cup_stack"}`；`/location` 返回当前点位和可选 pose。VLA `/status` 返回 `{"state":"idle|inferencing|error"}`。这些状态用于避免 Agent 在旧动作仍运行时重复下发动作；安全急停、人员检测和限位仍必须由机器人安全层独立负责。

代码本身不依赖 Windows 路径，使用 Python 3.11+、`pathlib` 和 YAML 配置；在项目目录执行 `python -m pip install -e .` 后，Windows、Linux、macOS 都通过 `python -m starbucks_agent` 使用同一套入口。

`/cancel` 必须尽快停止尚未完成的动作，并返回：

```json
{"ok": true, "request_id": "req-001"}
```

Harness 的客户端超时只能停止等待，不能保证远端动作停止；所以 VLA 和导航服务都必须实现请求级 deadline 和 `/cancel`。

Agent 还会为每个 VLA 步骤和导航调用启动本地 watchdog。预算优先读取 `runtime.step_timeouts[step]` / `runtime.nav_timeouts[step]`，其次读取饮品 YAML 步骤里的 `timeout_s` / `nav_timeout_s`，最后才使用 `runtime.step_timeout_s` / `runtime.nav_timeout_s` 兜底。预算耗尽时 Agent 立即调用 `/cancel`，把本次尝试归为 `timeout`，再交给 GPT `diagnose` 和 `config/recovery.yaml`；服务端不能只返回“仍在推理”而不响应 deadline。

GPT 返回 `accept/pass` 也不会自动放行；只有当前 recovery case 明确设置 `allow_accept: true` 且把该动作列入 `actions` 时才允许。真机默认保持关闭。

`deadline_ms` 是绝对 Unix 毫秒时间戳，不是相对时长。Harness 和服务端必须使用同步时钟（建议 NTP）；时钟偏差会等比例改变实际截止时间。Harness 的 Remote adapter 在调用方未提供值时，会按本地请求超时自动补齐一个绝对时间戳，但服务团队仍应按该字段实现截止控制。

## VLA

可选的初始观测端点：

```http
POST /observation
{"step":"order_start"}
```

返回 `observation` 对象。没有该端点时，Harness 会使用空观测启动，并要求第一次 `/infer`
返回完整观测；真机接入建议实现该端点，确保第一步也能看到相机和机器人状态。

```http
POST /infer
```

请求：

```json
{
  "step": "pick_cup",
  "task_token": "pick_cup",
  "instruction": "从杯架取一只空杯",
  "horizon": 16,
  "request_id": "vla-001",
  "deadline_ms": 1790000000000,
  "cancel_token": "token",
  "capture_observation": true
}
```

返回 `chunk` 和 `meta.measure`。所有取放、贴标、加料、咖啡机操作、压盖和交付动作都由 VLA 执行。VLA 可以返回自报结果，但 Harness 不直接使用 `ok` 作为最终完成判断。

VLA 可以返回最新观测，供 Harness 做验证或在异常时交给 GPT；下一次 `/infer` 不要求 Agent 把这份观测再传回去：

```json
{
  "measure": {"cup_in_hand": true},
  "observation": {
    "images": {"front": "..."},
    "joints": [],
    "eef": {},
    "measurements": {"cup_in_hand": true}
  },
  "vla_status": "success"
}
```

`vla_status` 可以是 `success`、`failure` 或 `unknown`。如果 `ok=true` 但没有 `measure`，Harness
会把结果视为 UNKNOWN，并调用 GPT `diagnose`；如果 VLA 标记 `uncertain`，同样会进入诊断；如果 `ok=false`，优先按明确失败进入有限恢复。

如果服务额外返回 `task_status`，可以取 `running`、`completed`、`failed` 或 `unknown`。`failed` 会直接进入 FAIL，`running/unknown` 会进入 UNKNOWN；它是辅助信号，不可逆步骤仍建议用 `measure` 或独立视觉确认，不能只凭自报的 `completed` 放行。

响应额外字段：`chunk` 为动作序列，`latency_ms` 为服务耗时。

步骤完成时，`meta.measure` 使用以下字段：

| step | measure |
|---|---|
| `pick_cup` | `cup_in_hand: true` |
| `label_cup` | `label_ok: true` |
| `add_syrup` | `syrup_pumps` |
| `brew` | `coffee_g` |
| `add_water` | `water_ml` |
| `add_milk` | `milk_ml` |
| `add_ice` | `ice_cubes` |
| `seal_lid` | `lid_ok: true` |
| `deliver` | `delivered: true` |
| `package` | `packaged: true` |

## 导航

```http
POST /go_to
```

```json
{
  "step": "pick_cup",
  "station": "cup_stack",
  "timeout_s": 30,
  "request_id": "nav-001",
  "deadline_ms": 1790000000000,
  "cancel_token": "token"
}
```

响应额外字段：`station` 为实际到达工作站，`pose` 为实际位姿，`latency_ms` 为导航耗时。

## LLM

```http
POST /parse_recipe
POST /diagnose
```

LLM 只用于配方解析和异常诊断，不是正常流程的最终裁判。

`/parse_recipe` 可以只返回 `drink_id`、`size`、`sweetness`、`serving` 等识别结果；Agent 会用本地 `config/drinks/*.yaml` 补齐默认值、数量和条件步骤。LLM 不应直接覆盖 YAML 中的配料数量或导航点位。

请求会带配置中的 `model` 字段；若配置提供了 API key，请求头为 `Authorization: Bearer <api_key>`。

LLM 配置示例：

```yaml
services:
  llm:
    url: http://127.0.0.1:8004
    model: gpt-6-astra
    # 仅接口测试使用；上传 GitHub 后立即作废
    api_key: ""
```

