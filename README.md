# starbucks-agent

Astribot S1 咖啡制作、视觉监控急停与底盘导航统一控制台。

> **当前交接基线（2026-12-31）**：项目已完成单机三标签后台（点单制作 / 订单队列 / 底盘导航）、SQLite 持久化排队、双通道视觉验收与掉杯急停、以及底盘独占安全门禁与实机联调；下一步重点为**迁移至新不锈钢 SMEG 吧台实景并重写操作步骤与视觉 Prompt**（详见 [后续优化与待办](docs/后续优化与待办.md)）。

## 核心能力与当前流程

1. **三标签统一控制台（`18765` 工作站 / `8765` Windows，`web/index.html`）**
   - **点单制作**：自然语言/表单下单、30fps `head / torso` 双视角实时画面、步骤实时进度与通道 1/2 视觉判定反馈。
   - **订单队列**：基于 SQLite（`runs/orders.db`）的常驻单机串行调度器，支持制作中持续加单、预计等待时间、鼠标拖拽插队与置顶、单条/批量清理、重启保留历史并安全暂停，以及异常急停后的 **3 路人工介入**（继续当前步 / 从头重做 / 跳过本单）。
   - **底盘导航**：2D 实时画布、逻辑软原点、线/角速度双滑块、点位与任意多点折线管理、桌子参考区、`WASDQE` 键盘微调、空格无条件急停、可拖动双视角相机浮窗，支持浅色/深色主题一键切换。

2. **当前饮品配置（仍基于旧实验木桌，迁移新吧台后需重写）**
   - **美式**（[config/drinks/americano.yaml](config/drinks/americano.yaml)）：默认（中杯、热、不加糖）执行 **6 步**（接单 → 取杯贴标 → 接浓缩 → 倒奶归位 → 倒入浓缩并放回小杯 → 压盖落位）；选加糖时在接浓缩后增加「加糖浆」（**7 步**），选冰饮时在压盖前增加「加冰」（最多 **8 步**）。
   - **拿铁**（[config/drinks/latte.yaml](config/drinks/latte.yaml)）：当前为 **4 步**往返导航联调流程（接单 → 原地取杯贴标 → 连续 2 次视觉静止确认后导航至 `制冰机` → 停留 3 秒自动导航返回 `原点`）。

3. **双通道视觉机制**
   - **通道 1 · 步骤成功验收（`services.llm`，默认 DeepSeek `deepseek-flash`）**：每步先按 `timeout_s` 预留等待并定期缓存过程帧，再合成 7 帧动态拼图（1 张 `NOW` 大图 + 最多 6 张 `PAST` 缩略图，可选叠加 `torso` 双视角）并按 `completion_criteria` 做严格全真聚合；接浓缩、倒奶、倒浓缩要求连续 2 张新帧确认（`completion_confirmations: 2`）。未完成时持续取新帧轮询（`max_visual_polls_per_step: 0`），不重发动作。
   - **通道 2 · 异常巡检急停（`services.anomaly_llm`，默认 Gemini `gemini-robotics-er-2-preview`）**：支持在 [config/default.yaml](config/default.yaml) 一行切换 `provider: gemini / deepseek` 与 `image_mode: auto / separate / montage`。全部桌面步骤默认并行监控翻杯/掉地（`object_dropped`，规则见 [config/recovery.yaml](config/recovery.yaml)），2 帧新图防抖确认后自动停止通道 1、取消 VLA、触发 `8002` 原地保持刹停并暂停队列等待人工介入；支持 `vision_archive_dir` 落盘每轮拼图与判定 JSON 供复盘。

## 底盘安全护栏与协同规则

- **话题独占硬门禁**：起步前检查 `/astribot_chassis/joint_space_command` 发布者（放行静默官方 SDK 句柄，拒绝重复桥接及第三方发布者）并执行 `250ms` 外部指令静默窗；运动中持续监听外部包，冲突立即原地保持刹停；Agent 收到冲突或预检 400 拒单后不再补发 `/cancel`。
- **安全原地保持刹停与空闲零发包**：`Bridge.stop()` 统一以 50Hz 连发 12 帧 `mode=1` 当前实测位姿保持包（彻底废弃 `mode=2 [0,0,0]`，防止官方 SDK 误读归零触发倒车）；`stop.sh` 退出或门禁前取消走关闭锁存，空闲态发送 **0 条**底盘指令。
- **跟踪偏差熔断与速度上限**：smoothstep 轨迹按 `1.5×` 峰值导数限速，实测-指令偏差超 `0.15 m / 12°` 自动原地保持刹停；多视角相机以 `head` 时间戳为准并自动丢弃滞后 `>2s` 的陈旧辅视角。
- **无条件软件急停**：网页红色急停按钮与空格键永不禁用，空闲与运动态均直接下发原地保持刹停，急停失败告警在全标签顶部常驻。
- **遥操 / VLA 共存规则**：与 VR 上身遥操联调底盘时，终端必须带 `--no-chassis`（或确认 `8093` 网页已勾选「禁用底盘遥控」），详见 [启动手册](docs/启动手册.md)；纯上身 VLA（如 `pi05` 的 `use_wbc=False`）天然 0 Hz 底盘发包，可直接共存。

## 快速上手与文档导航

| 文档 | 内容说明 |
|---|---|
| [docs/启动手册.md](docs/启动手册.md) | Windows / 工作站部署启动、密钥配置、`--no-chassis` 遥操联调、日志查看 |
| [docs/接口说明.md](docs/接口说明.md) | `8001` VLA、`8002` 底盘导航、`8003` 相机、`18765/8765` Agent 与订单队列 HTTP 协议 |
| [docs/后续优化与待办.md](docs/后续优化与待办.md) | 当前待办清单（新吧台场景迁移、磁盘清理、OKR 规划）及**机器人端仓库外改动/回滚位置** |

> **交接提示**：GitHub 仓库不含任何 API Key、主机 SSH 密码及工作站现场 `data/quick_maps/` 点位文件。新环境安装依赖执行 `python -m pip install -e .`（Python 3.10+），运行前按 [启动手册](docs/启动手册.md) 填入模型密钥（支持 YAML 或环境变量 `COFFEE_LLM_API_KEY` / `COFFEE_ANOMALY_LLM_API_KEY`）。

## 代码结构

| 路径 | 职责 |
|---|---|
| `starbucks_agent/app.py` | HTTP 服务、CLI 入口与控制台路由 |
| `starbucks_agent/engine.py` | 单杯调度、双通道视觉轮询、异常急停与自动回位 |
| `starbucks_agent/anomaly.py` | 通道 2 异常防抖状态机（`FailureTracker`）与规则解析 |
| `starbucks_agent/plan.py` | 订单解析（LLM / 本地回退）与饮品步骤编排 |
| `starbucks_agent/clients.py` | VLA / 导航 / 相机 / DeepSeek / Gemini 远程客户端与拼图构建 |
| `starbucks_agent/order_store.py` & `queue_manager.py` | SQLite 持久化订单库（`runs/orders.db`）与后台常驻串行队列 |
| `starbucks_agent/config.py` & `state.py` & `mock.py` | 配置热重载、状态数据结构与离线替身 |
| `web/index.html` | 单文件三标签统一控制台前端 |
| `astribot_navigation/` | `8002` 底盘导航服务（控制器、Orin ROS 2 SSH 桥接、HTTP API、点位/折线存储） |
| `services/` | `workstation.py`（一键启停与动态 Wi-Fi 转发）、`vla_stub/`（`8001`）、`camera_bridge/`（`8003`） |
| `config/` | `default.yaml`、`scene.yaml`、`recovery.yaml`、`drinks/{americano,latte}.yaml`（每次下单热重载） |

## 离线测试

```bash
python -m unittest discover -s tests -q
PYTHONPATH=astribot_navigation python -m unittest discover -s astribot_navigation/tests -q
python -m starbucks_agent --impl mock --cups 1 --order "大杯美式"
```

分享纯源码归档可执行 `git archive --format=zip -o ../starbucks-agent-source.zip HEAD`（避免打包本机私有交接文档、密钥与运行日志）。
