# 服务接口

本项目只负责 Agent/Harness。导航、VLA、设备控制和 LLM 在局域网内提供 HTTP 服务。

服务地址、工作站点位、GPT 模型和接口测试 API key 配置见项目根目录的 `config/default.yaml`。该 key 仅用于测试，上传 GitHub 后必须作废；Harness 只把它放在 LLM 请求的 `Authorization: Bearer ...` 请求头中，不会写入日志。

## 通用规则

请求必须带：

- `step`：当前流程步骤
- `request_id`：请求唯一 ID
- `deadline_ms`：请求截止时间，Unix 毫秒时间戳
- `cancel_token`：可选取消凭证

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

`/cancel` 必须尽快停止尚未完成的动作，并返回：

```json
{"ok": true, "request_id": "req-001"}
```

Harness 的客户端超时只能停止等待，不能保证远端动作停止；所以 VLA、导航和设备服务都必须实现请求级 deadline 和 `/cancel`。

`deadline_ms` 是绝对 Unix 毫秒时间戳，不是相对时长。Harness 和服务端必须使用同步时钟（建议 NTP）；时钟偏差会等比例改变实际截止时间。Harness 的 Remote adapter 在调用方未提供值时，会按本地请求超时自动补齐一个绝对时间戳，但服务团队仍应按该字段实现截止控制。

## VLA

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
  "observation": {
    "images": {},
    "joints": [],
    "eef": {},
    "measurements": {}
  }
}
```

返回 `chunk` 和 `meta.measure`。VLA 可以返回自报结果，但 Harness 不直接使用 `ok` 作为最终完成判断。

响应额外字段：`chunk` 为动作序列，`latency_ms` 为服务耗时。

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

## 设备/PLC

```http
POST /run
```

```json
{
  "step": "add_syrup",
  "device": "pump",
  "action": "dispense",
  "params": {"pumps": 2},
  "request_id": "plc-001",
  "deadline_ms": 1790000000000,
  "cancel_token": "token"
}
```

响应额外字段：`device` 为实际执行设备，`latency_ms` 为设备调用耗时。

## LLM

```http
POST /parse_recipe
POST /diagnose
POST /review
```

LLM 只用于配方解析、异常诊断和复核，不是正常流程的最终裁判。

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

