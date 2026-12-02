# starbucks-agent

Astribot S1 咖啡制作与底盘导航统一控制台。LLM 从订单识别饮品和规格，Agent 按饮品 YAML 补齐默认值、计算用量，依次把动作指令发到工作站（`8001`）与底盘导航服务（`8002`）。遥操员执行桌面动作，多模态 LLM 用 `head`（可选叠加 `torso` 双视角）画面验收；跨工位移动前须先通过视觉静止门禁与 ROS 2 底盘话题独占门禁。

现场的美式和拿铁默认均为中杯、热、不另外加糖（加冰分热/少冰/正常冰/多冰，加糖分不另外加糖/少糖/标准糖/多糖）。当前饮品配置：
- **美式**（[americano.yaml](config/drinks/americano.yaml)）：完整 6 步桌面制作流程（接单 → 取杯贴标 → 接浓缩 → 倒奶归位 → 倒入浓缩并放回白色底盒 → 压盖并移至白色底盒左半边）；点单选加糖时在接浓缩后增加「加糖浆」，选冰饮时在压盖前增加「加冰」。
- **拿铁**（[latte.yaml](config/drinks/latte.yaml)）：当前 3 步导航联调流程（接单 → 原地取杯贴标 → 连续 3 次视觉静止与收臂确认后导航至制冰机点位）。

杯型、糖度和冰量的用量保存在配方中，下发的遥操指令只描述动作。

每个遥操动作先按饮品 YAML 的 `timeout_s` 定期缓存 head 过程帧，再把当前大图（NOW）和最多六张历史小图（PAST `#1~#6`，2×3 排布）拼成 7 帧动态拼图，连同步骤指令、验收判据与 `completion_criteria` 分项发给视觉模型做全真聚合核验。当前视频调校值为取杯 30 秒、接浓缩 10 秒、倒奶 55 秒、倒浓缩 35 秒、压盖落位 40 秒，加糖和加冰为 20 秒。接浓缩、倒牛奶与倒入浓缩要求两张不同时间戳的视觉结果连续确认（`completion_confirmations: 2`），其余步骤默认一次确认。`timeout_s` 是首次验收的预留时间，不是失败截止时间；模型返回未完成时，Agent 立即取新帧继续识别，直到确认完成才下发下一条指令。操作员可随时按网页红色急停按钮或空格键无条件刹停底盘并中止订单。

## 底盘安全护栏与协同规则（`v0.9.2`）

- **话题独占硬门禁**：起步前检查 `/astribot_chassis/joint_space_command` 发布者（放行静默状态的官方常驻 SDK 句柄，拒绝重复桥接及第三方发布者）并执行 `250ms` 外部指令静默窗；运动中持续监听外部包，发现冲突立即 50Hz 连发 12 帧 `mode=1` 当前实测位姿保持刹停。Agent 收到 `chassis_topic_conflict` 或预检 400 拒单时不再补发 `/cancel`，杜绝向活跃外部发布者话题注入刹停包。
- **安全原地保持刹停与空闲零发包**：`Bridge.stop()` 统一采用 `mode=1` 原地保持（`[cur_x, cur_y, cur_yaw, 0..0]`），彻底废弃 `mode=2 [0,0,0]`（防止官方 SDK `get_desired_joints_position()` 误读归零触发倒车）；`stop.sh` 退出或门禁前取消时采用关闭锁存 `cancel_if_active(closing=True)`，空闲态发送 **0 条**底盘消息。
- **跟踪偏差熔断与速度上限**：smoothstep 插值轨迹按 `1.5×` 峰值导数限速，实测与指令偏差超 `0.15 m / 12°` 自动原地保持刹停；多视角相机（`[head, torso]`）以 `head` 时间戳为准并自动丢弃滞后 `>2s` 的陈旧辅视角。
- **无条件软件急停**：人工点击网页红色急停或按空格键时，空闲与运动态均直接下发 50Hz 原地保持刹停；前端急停永不禁用，且软件急停失败告警常驻双标签顶部可见。
- **遥操 / VLA 共存规则**：与 VR 上身遥操联调时，必须在工作站终端运行 `start_teleop.sh --no-chassis`（底盘 `0 Hz`），在 `8093` 仅点下方「启动」，**切勿点左上角「启动遥操作」**（见[启动手册](docs/启动手册.md)）；纯上身 VLA（如 `pi05` 的 `use_wbc=False` 配置）天然 0 Hz 底盘发包，可直接与 `8002` 共存。

## 启动

Windows（有线 `192.168.0.4`）、工作站（有线 `192.168.0.3`）和机器人接在同一台交换机上。Orin（`192.168.0.11:8003`）提供 `head / torso` 双视角实时画面，工作站运行遥操桩（`8001`）、底盘导航桥接（`8002`）与统一控制台（`18765`；Linux 工作站用 `bash start.sh` / `bash stop.sh` 一键启停）。

Python 3.10+，新环境在项目目录执行 `python -m pip install -e .`。Windows 和 Linux 共用同一套代码，每次只运行一个 Agent。两种部署的命令、页面和 Wi-Fi 地址见[启动手册](docs/启动手册.md)。请求和返回值见[接口文档](docs/接口说明.md)。

## 配置

- [default.yaml](config/default.yaml) 管理服务地址、模型、通信超时和默认动作指令。`runtime.max_visual_polls_per_step` 默认 `0`，表示持续识别。
- [饮品配方](config/drinks) 管理规格、步骤、等待时间和视觉判据。新增制作步骤默认使用 head 7 帧动态拼图，`timeout_s` 决定何时首次验收，`completion_check` / `completion_criteria` / `completion_confirmations` 控制视觉核验。步骤内的 `instruction` 优先于默认指令。
- [scene.yaml](config/scene.yaml) 管理点位与导航开关；[recovery.yaml](config/recovery.yaml) 保留后续恢复策略，当前关闭。

等待时间优先使用饮品步骤的 `timeout_s` / `nav_timeout_s`，其次是可选的 `runtime.step_timeouts` / `runtime.nav_timeouts`（按步骤 ID 设置），最后取全局 `runtime.step_timeout_s` / `runtime.nav_timeout_s`。启用恢复后，可用顶层 `recovery_file` 指向其他策略文件，默认读取配置目录下的 `recovery.yaml`。

## 离线测试

```bash
python -m unittest discover -s tests -q
PYTHONPATH=astribot_navigation python -m unittest discover -s astribot_navigation/tests -q
python -m starbucks_agent --impl mock --cups 1 --order "大杯美式"
```

网页和 CLI 共用 `starbucks_agent/app.py`。读代码可依次看 `plan.py`（生成配方和指令）、`engine.py`（按步调度）、`clients.py`（调用服务和拼图）。`web/index.html` 是集成了点单、实时相机与底盘导航的统一控制台，`services/vla_stub/vla_stub.py` 提供 8001 纯接口桩。

CLI 将杯次结果写入 `runs/`。每轮视觉识别日志在 `runs/services/vision.log`，查看命令见[启动手册](docs/启动手册.md)。部署交接信息见本机私有文件 `docs/PROJECT_CONTEXT.md`。

分享已提交的源码可执行 `git archive --format=zip -o ../starbucks-agent-source.zip HEAD`。直接压缩整个目录会带上本机的 SSH 交接资料和运行记录。
