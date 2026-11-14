# 设计说明

## 责任边界

- 业务层：订单、配方、流程顺序
- Harness：状态、调度、重试、超时、取消、记忆、复核
- VLA：在技能约束内生成所有操作动作
- 导航：移动到工作站并返回到位状态
- 安全层：急停、限位、人员检测、力/速度限制

LLM 不直接拥有底层执行权限，只能通过诊断、复核或技能参数影响流程。

## 配置边界

场景工作站放在 `config/scene.yaml`，饮品选项、配方、步骤和恢复策略放在 `config/drinks/*.yaml`；服务地址、超时和实现选择放在 `config/default.yaml`。代码只保留 Skill 的执行逻辑、接口契约和判定逻辑。订单会先解析饮品选项，再生成本杯步骤。场景位姿以现场配置为准，仓库中的 `null` 只是待联调占位。

实现选择也放在 YAML 的 `runtime.impl` 和 `runtime.impl_overrides`；页面或 CLI 的显式选择优先，环境变量只作为无显式选择时的临时覆盖。

## 三态判定

每步使用 `PASS / FAIL / UNKNOWN`：

- `PASS`：`meta.measure` 确认完成
- `FAIL`：`meta.measure` 确认失败，进入有限恢复
- `UNKNOWN`：无法判断；关键步骤按失败，配置了 `need_review` 的步骤进入复核

`VLAResult.ok` 只表示服务调用成功，不代表任务完成。GPT 只处理异常和复核，不负责正常路径的最终判定。

LLM 配方解析服务不可用时，remote 适配器回退到 YAML 配方目录；诊断和复核仍按远程服务处理。

## 为什么用 mock

导航和 VLA 服务尚未接入时，mock 必须支持成功、失败、不确定和超时注入。这样可以先验证编排和恢复路径。

## 为什么接口和编排分离

Harness 不依赖导航或模型的具体实现，只依赖请求/响应契约。真服务接入时替换 adapter，不改流程代码。

## 为什么导航放在编排层

导航是跨技能的横向能力。饮品步骤只声明目标工作站，编排器负责判断当前位置是否变化；连续步骤在同一工作站执行，不重复调用导航。

## 为什么需要 request deadline 和 cancel

客户端 timeout 只能停止等待，不能保证远端动作停止。真机服务必须支持请求级截止时间和 `/cancel`，否则可能出现 Harness 已进入恢复，但旧动作仍在执行的风险。

## 当前执行状态机

一杯订单的状态由 Harness 维护，LLM 和 VLA 只能返回建议或动作，不能跳过状态：

```text
RECEIVING → PLANNING → NAVIGATING → INFERENCING → EXECUTING
                                     ↓              ↓
                                  OBSERVING ← VERIFYING
                                      ↓
                                  RECOVERING
                                      ↓
                               DONE / ABORTED
```

每次 VLA 调用都带上一轮观测，并限制为短 horizon。VLA 返回后，Harness 保存新的图片、关节、末端和
measure，下一次推理使用这份新观测。明确失败进入恢复；UNKNOWN 或缺少 measure 时由 GPT 诊断选择
retry、pass、manual 或 abort。导航失败使用同一套有限恢复链，并在重试前发送 cancel。

## 审计频率

有可靠硬测量的步骤不需要每次都调用 GPT。Harness 按跨杯 Memory 统计调整周期审计间隔：早期样本少、
出现失败或 UNKNOWN 时每次审计；连续成功达到阈值后降低到每 2 或每 4 次审计。硬测量仍然每次执行，
降低的是 GPT 审计频率，不是安全判定频率。

## 订单级调度

`OrderScheduler` 借鉴 RoboOS 的订单队列和失败暂停语义。它维护 queued/making/completed/failed 状态，
默认对共享机器人串行执行；整单失败可以有限重排队，最终失败会暂停后续订单，调用方确认后再恢复。
多机器人并行需要为每个 worker 提供独立的 Runtime、端口和资源锁，不能直接共享一个 MockPlant 或真实设备会话。

## 三服务部署和替换边界

第一版的运行边界是 Agent/Harness、VLA HTTP 服务和导航 HTTP 服务。Agent 还会调用 GPT-6-Astra 作为大脑，但 GPT 目前是独立的 LLM 端口；后续可以再增加数据库、前端或设备驱动，不需要改变当前任务状态机。真实上位机可以把 Agent 部署到 Linux，VLA 与导航放在本机或局域网，配置文件只保存服务地址和协议参数。

全局 `runtime.impl: remote` 会把三个端口都切到 HTTP；`runtime.impl_overrides` 可逐端口切换，适合先用 mock 验证剩余链路。切换 URL 不能替代真实服务适配：VLA 必须支持 `/infer`、`/observation`、`/cancel`，导航必须支持 `/go_to`、`/cancel`，响应中应带 `request_id`、`ok`、`meta.measure` 或 `meta.uncertain`；VLA 每次请求可使用不同 instruction，但模型实例可以保持同一个。

`scene.yaml` 中的 pose、站点能力和 `drinks/*.yaml` 中的配方数量是现场接入前的占位参数。真实机器人接入时优先替换这些 YAML 和服务 URL；流程代码不应把具体坐标、杯型数量或模型训练文本写死。

