# 设计说明

## 责任边界

- 业务层：订单、配方、流程顺序
- Harness：状态、调度、重试、超时、取消、记忆、恢复策略
- VLA：在技能约束内生成所有操作动作
- 导航：移动到工作站并返回到位状态
- 安全层：急停、限位、人员检测、力/速度限制

LLM 不直接拥有底层执行权限，只能通过订单识别、异常诊断或技能参数影响流程。

## 配置边界

场景工作站放在 `config/scene.yaml`，饮品选项、配方和步骤放在 `config/drinks/*.yaml`，失败/未知恢复策略放在 `config/recovery.yaml`；服务地址、超时和实现选择放在 `config/default.yaml`。代码只保留 Skill 的执行逻辑、接口契约和判定逻辑。订单会先解析饮品选项，再生成本杯步骤。场景位姿以现场配置为准，仓库中的 `null` 只是待联调占位。

实现选择也放在 YAML 的 `runtime.impl` 和 `runtime.impl_overrides`；页面或 CLI 的显式选择优先，环境变量只作为无显式选择时的临时覆盖。

## 三态判定

每步使用 `PASS / FAIL / UNKNOWN`：

- `PASS`：`meta.measure` 确认完成
- `FAIL`：`meta.measure` 确认失败，进入有限恢复
- `UNKNOWN`：无法判断；当前步骤立即交给 GPT 诊断，只有 recovery case 明确允许 `accept` 才能放行，否则重试或暂停人工处理

`VLAResult.ok` 只表示服务调用成功，不代表任务完成。GPT 只处理 FAIL/UNKNOWN、异常和 watchdog 超时，不负责正常 PASS 路径的动作规划。

LLM 配方解析服务不可用时，remote 适配器回退到 YAML 配方目录；异常诊断仍按远程服务处理。

## 为什么用 mock

导航和 VLA 服务尚未接入时，mock 必须支持成功、失败、不确定和超时注入。这样可以先验证编排和恢复路径。

## 为什么接口和编排分离

Harness 不依赖导航或模型的具体实现，只依赖请求/响应契约。真服务接入时替换 adapter，不改流程代码。

## 为什么导航放在编排层

导航是跨技能的横向能力。饮品步骤只声明目标工作站，编排器负责判断当前位置是否变化；连续步骤在同一工作站执行，不重复调用导航。

## 为什么需要 request deadline 和 cancel

客户端 timeout 只能停止等待，不能保证远端动作停止。真机服务必须支持请求级截止时间和 `/cancel`，否则可能出现 Harness 已进入恢复，但旧动作仍在执行的风险。

## 当前执行状态机

一杯订单的状态由 Harness 维护，LLM 和 VLA 只能返回识别结果、动作和诊断，不能跳过状态：

```text
RECEIVING → PLANNING → NAVIGATING → EXECUTING → VERIFYING
                              ↑          ↓          ↓
                              └──── RECOVERING ─────┘
                                      ↓
                               DONE / ABORTED
```

订单规划阶段先由 LLM 识别饮品和显式选项，再由 Agent 根据饮品 YAML 补齐默认值、数量和条件步骤；YAML 是执行配方的最终来源。每个步骤开始前读取导航当前位置，只有当前位置不是目标点位时才调用导航；导航和 VLA 都先检查服务状态。

每次 VLA 调用只替换当前步骤的 instruction，并限制为短 horizon；真实 VLA 服务在机器人侧自动读取相机、关节和末端位姿。VLA 返回的 observation 是 Harness 的验证/诊断资料，不要求下一次推理原样传回。明确失败进入恢复；UNKNOWN 或缺少 measure 时由 GPT 诊断。导航失败使用同一套有限恢复链，并在重试前发送 cancel。

对外只保留 `PASS / FAIL / UNKNOWN` 三态。`ok=false`、measure 不达标、没有 measure、服务超时等内部原因会先归并为 FAIL 或 UNKNOWN，再交给 GPT。GPT 不生成新的机器人动作，而是从 `config/recovery.yaml` 选择 `retry`、`reobserve`、`manual` 或 `abort`；Harness 负责校验候选动作、控制预算和实际执行。

## 诊断调用边界

正常 PASS 路径不调用 GPT。Harness 每次仍然执行本地 measure 判定；只有 FAIL、UNKNOWN、服务异常或 watchdog 超时才读取最新观测并调用 GPT。Memory 暂时只记录步骤统计和 success_rate，便于后续根据真实数据增加抽样策略，不让第一版在正常动作环中引入额外延迟。

每个步骤有本地 watchdog 和远端 `deadline_ms`。预算按 `default.yaml` 的 `step_timeouts` / `nav_timeouts`、饮品 YAML 单步 `timeout_s` / `nav_timeout_s`、全局兜底值依次解析。VLA 或导航在预算内没有返回时，Harness 先调用对应的 `/cancel`，将结果归为 `timeout`，再交给 GPT 和 `config/recovery.yaml`。这解决了“模型一直推理但不返回失败”的卡死路径；服务端仍必须真正响应 deadline 和 cancel，安全层不依赖 GPT。

## 订单级调度

`OrderScheduler` 借鉴 RoboOS 的订单队列和失败暂停语义。它维护 queued/making/completed/failed 状态，
默认对共享机器人串行执行；整单失败可以有限重排队，最终失败会暂停后续订单，调用方确认后再恢复。
多机器人并行需要为每个 worker 提供独立的 Runtime、端口和资源锁，不能直接共享一个 MockPlant 或真实设备会话。

## 状态和位置接口

第一版保留最小真机接口：导航服务提供 `GET /status`、`GET /location`、`POST /go_to`、`POST /cancel`；VLA 服务提供 `GET /status`、`POST /infer`、`POST /cancel`，`/observation` 只作为可选调试接口。Agent 每个步骤前读取当前位置，导航只负责到达目标点，VLA 请求携带当前 subtask 的 instruction；相机图像由 VLA 服务在 `/infer` 内自动采集。以后如果导航和 VLA 由同一个机器人网关统一管理，可以把两个 `/status` 合并为一个网关状态接口，编排层不需要改变。

## Memory 和数据库边界

第一版的 Memory 只保存跨杯的步骤统计：pass、fail、unknown、attempts、success_rate 和每杯 JSON 账本，用于复盘和后续策略分析，不保存图像、不替代实时设备状态，也不参与动作控制。它用 JSON 文件足够跑通单机单机器人；接入多进程、断电恢复、前端查询或多机器人后，再把同一组事件写入 SQLite/PostgreSQL。不要在第一版为了“记忆”引入向量库或复杂长期记忆。

## 三服务部署和替换边界

第一版的运行边界是 Agent/Harness、VLA HTTP 服务和导航 HTTP 服务。Agent 还会调用 GPT-6-Astra 作为大脑，但 GPT 目前是独立的 LLM 端口；后续可以再增加数据库、前端或设备驱动，不需要改变当前任务状态机。真实上位机可以把 Agent 部署到 Linux，VLA 与导航放在本机或局域网，配置文件只保存服务地址和协议参数。

全局 `runtime.impl: remote` 会把三个端口都切到 HTTP；`runtime.impl_overrides` 可逐端口切换，适合先用 mock 验证剩余链路。切换 URL 不能替代真实服务适配：VLA 必须支持 `/status`、`/infer`、`/cancel`，导航必须支持 `/status`、`/location`、`/go_to`、`/cancel`，响应中应带 `request_id`、`ok`、`meta.measure` 或 `meta.uncertain`；VLA 每次请求可使用不同 instruction，但模型实例可以保持同一个。Agent 不上传上一轮相机图像，VLA 服务应自行读取当前视角和位姿。

`scene.yaml` 中的 pose、站点能力和 `drinks/*.yaml` 中的配方数量是现场接入前的占位参数。真实机器人接入时优先替换这些 YAML 和服务 URL；流程代码不应把具体坐标、杯型数量或模型训练文本写死。

## 参考项目的取舍

当前实现只吸收四个项目中适合单机器人咖啡流程的部分，没有复制它们的仿真器、训练代码或多机器人基础设施：

- **RoboProbe**：采用“模型提出动作、Harness 校验观测和工具契约”的边界。LLM/VLA 不能绕过本地状态、点位和完成判定。
- **fast-harness**：采用 Python 主循环、刷新观测和失败后的有限恢复。这里把复杂的经验库简化成步骤级 JSON 统计，正常动作不额外调用 GPT。
- **RoboDoctor**：采用“当前观测→诊断→有限干预→记录经验”的思路，保留 GPT 识别抓空、掉杯等视觉失败的接口；暂时不做策略权重更新、自动改代码或递归自我改进。
- **RoboOS**：采用 brain/cerebellum/skill 的分层和单机器人串行订单语义。当前只实现一个 Agent、一个 VLA、一个导航服务，不引入 RoboOS 的 Redis、多机器人 master/slaver 和共享时空记忆。

第一版的真实执行路径是：Agent 读取订单并生成 YAML 约束下的计划，查询当前位置，按步骤导航，调用 VLA，读取结果和观测，判定/诊断，记录本杯结果，再开始下一杯。

